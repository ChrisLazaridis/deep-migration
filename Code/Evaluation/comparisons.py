"""Lineage-gated paired bootstrap and explicitly unpaired comparisons."""
from __future__ import annotations

import itertools
import json
from typing import Any, Mapping

import numpy as np
import pandas as pd

from Metrics.core import _calculate_model_metrics
from Scientific_Protocol.artifacts import ArtifactError, sha256_json
from Scientific_Protocol.constants import BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED

from Comparison.contracts import FINAL_SEEDS, KNOCKOUT_TOWERS, SURGE_THRESHOLD
from Comparison.registry import validate_structural_knockout_pair

from .contracts import ModelDescriptor
from .bootstrap import (
    CorridorSufficientStatistics,
    bootstrap_count_matrix,
    paired_bootstrap_vectorized,
)
from .flow import canonical_log_to_flow, FlowReconstructionError


PAIRED_METRICS = (
    "MAE",
    "RMSE",
    "R2",
    "CPC",
    "Log_MAE",
    "Log_RMSE",
    "Surge_Precision",
    "Surge_Recall",
    "Surge_F1",
    "WAPE",
)

BOOTSTRAP_GROUPING = "corridor_cluster"
BOOTSTRAP_SD_DDOF = 1


def _validate_pair(
    left: ModelDescriptor, right: ModelDescriptor
) -> str:
    """Authorize pairing from recorded study lineage and a matching seed.

    Args:
        left: Principal Fusion model descriptor.
        right: Other principal condition or its matched structural knockout.

    Returns:
        The lineage basis published for the paired comparison.

    Raises:
        ArtifactError: If the pair lacks the required seed or lineage evidence.
    """
    if left.seed is None or right.seed is None or left.seed != right.seed:
        raise ArtifactError("Paired stochastic comparison requires matching real seeds.")
    if left.family != "fusion" or right.family != "fusion":
        raise ArtifactError(
            "Numeric seeds do not authorize pairing for these model identities."
        )

    # 1. Check parent/knockout pairs against the structural registry contract.
    if right.entry.get("parent_model_identity") == left.model_identity:
        validate_structural_knockout_pair(left.entry, right.entry)
        return "parent_vs_single_representation_knockout"
    if {left.condition, right.condition} != {"rolling", "rf_distill"}:
        raise ArtifactError("Numeric seeds do not authorize pairing for these model identities.")

    # 2. Require the exact common student initialization for the two full fits.
    if not left.pairing_lineage_id or left.pairing_lineage_id != right.pairing_lineage_id:
        raise ArtifactError("Paired comparison lacks a shared nonempty pairing lineage.")
    for field in (
        "tower_bundle_hash",
        "initial_student_state_hash",
        "sampler_plan_hash",
        "randomness_plan_hash",
    ):
        if not left.entry.get(field) or left.entry.get(field) != right.entry.get(field):
            raise ArtifactError(f"Paired comparison lineage differs in {field}.")
    return "plan2_shared_fusion_initialization"


def _metric_frame(
    ledger: pd.DataFrame,
    *,
    descriptor: ModelDescriptor,
    common_keys: pd.DataFrame,
) -> pd.DataFrame:
    keys = ["Year_Idx", "Source_Index", "Destination_Index"]
    frame = common_keys.merge(ledger, on=keys, how="left", validate="one_to_one")
    label = descriptor.slug
    required = {
        f"Pred_Log_{label}",
        f"Pred_Flow_{label}",
        "True_Log",
        "True_Flow",
        "Prev_Log",
        "Prev_Flow",
        "Corridor",
        "Per_Corridor_Eval_Eligible",
    }
    if not required <= set(frame):
        raise ArtifactError("Paired ledger lacks canonical metric columns.")
    return frame


def paired_bootstrap(
    *,
    left: ModelDescriptor,
    right: ModelDescriptor,
    left_ledger: pd.DataFrame,
    right_ledger: pd.DataFrame,
    replicate_count: int = BOOTSTRAP_REPLICATES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Corridor-cluster paired deltas for one lineage-valid seed."""
    if int(replicate_count) < 2:
        raise ArtifactError("Paired bootstrap requires at least two replicates.")

    basis = _validate_pair(left, right)
    keys = ["Year_Idx", "Source_Index", "Destination_Index"]
    common = left_ledger[keys].sort_values(keys).reset_index(drop=True)
    right_keys = right_ledger[keys].sort_values(keys).reset_index(drop=True)
    if not common.equals(right_keys):
        raise ArtifactError("Paired comparison ledgers have different key universes.")
    left_frame = _metric_frame(left_ledger, descriptor=left, common_keys=common)
    right_frame = _metric_frame(right_ledger, descriptor=right, common_keys=common)
    parity = [
        *keys,
        "True_Log",
        "True_Flow",
        "Per_Corridor_Eval_Eligible",
    ]
    if not left_frame[parity].equals(right_frame[parity]):
        raise ArtifactError("Paired comparison truth/eligibility inventories differ.")
    eligible = left_frame["Per_Corridor_Eval_Eligible"].astype(bool)
    left_frame = left_frame.loc[eligible].copy()
    right_frame = right_frame.loc[eligible].copy()
    if not left_frame[
        [*keys, "True_Log", "True_Flow", "Prev_Log", "Prev_Flow"]
    ].reset_index(drop=True).equals(
        right_frame[
            [*keys, "True_Log", "True_Flow", "Prev_Log", "Prev_Flow"]
        ].reset_index(drop=True)
    ):
        raise ArtifactError(
            "Paired eligible rows differ in truth or directly observed lag state."
        )
    corridors = tuple(sorted(left_frame["Corridor"].astype(str).unique()))
    if not corridors:
        raise ArtifactError("Paired bootstrap has no eligible corridors.")
    plan_hash = sha256_json(
        {
            "ordered_corridors": list(corridors),
            "replicate_count": int(replicate_count),
            "bootstrap_seed": int(bootstrap_seed),
            "grouping": BOOTSTRAP_GROUPING,
            "sample_sd_ddof": BOOTSTRAP_SD_DDOF,
        }
    )
    try:
        left_flow = canonical_log_to_flow(
            left_frame[f"Pred_Log_{left.slug}"].to_numpy(dtype=np.float64),
            context=f"paired {left.model_identity}",
        )
        right_flow = canonical_log_to_flow(
            right_frame[f"Pred_Log_{right.slug}"].to_numpy(dtype=np.float64),
            context=f"paired {right.model_identity}",
        )
    except FlowReconstructionError as exc:
        raise ArtifactError(str(exc)) from exc
    left_stats = CorridorSufficientStatistics.from_arrays(
        corridor=left_frame["Corridor"].to_numpy(dtype=str),
        true_flow=left_frame["True_Flow"].to_numpy(dtype=np.float64),
        predicted_flow=left_flow,
        true_log=left_frame["True_Log"].to_numpy(dtype=np.float64),
        predicted_log=left_frame[f"Pred_Log_{left.slug}"].to_numpy(dtype=np.float64),
        previous_log=left_frame["Prev_Log"].to_numpy(dtype=np.float64),
        surge_threshold=SURGE_THRESHOLD,
    )
    right_stats = CorridorSufficientStatistics.from_arrays(
        corridor=right_frame["Corridor"].to_numpy(dtype=str),
        true_flow=right_frame["True_Flow"].to_numpy(dtype=np.float64),
        predicted_flow=right_flow,
        true_log=right_frame["True_Log"].to_numpy(dtype=np.float64),
        predicted_log=right_frame[f"Pred_Log_{right.slug}"].to_numpy(dtype=np.float64),
        previous_log=right_frame["Prev_Log"].to_numpy(dtype=np.float64),
        surge_threshold=SURGE_THRESHOLD,
    )
    counts = bootstrap_count_matrix(
        len(corridors), int(replicate_count), int(bootstrap_seed)
    )
    vectorized = paired_bootstrap_vectorized(
        left=left_stats, right=right_stats, count_matrix=counts
    )
    seed_rows = []
    bootstrap_rows = []
    for metric in PAIRED_METRICS:
        values = np.asarray(vectorized[metric]["replicates"], dtype=np.float64)
        point = float(vectorized[metric]["point"])
        common_fields = {
            "Left_Model_Identity": left.model_identity,
            "Right_Model_Identity": right.model_identity,
            "Left_Seed": int(left.seed),
            "Right_Seed": int(right.seed),
            "Metric": metric,
            "Pairing_Lineage_ID": left.pairing_lineage_id,
            "Pairing_Basis": basis,
            "Comparison_Type": "lineage_valid_paired",
            "Delta_Definition": "left_minus_right",
            "Per_Seed_Delta": point,
            "Corridor_Bootstrap_Plan_Hash": plan_hash,
            "Bootstrap_Seed": int(bootstrap_seed),
            "Bootstrap_Replicate_Count": int(replicate_count),
            "Bootstrap_Grouping": BOOTSTRAP_GROUPING,
            "Bootstrap_SD_DDOF": BOOTSTRAP_SD_DDOF,
            "Bootstrap_SE": float(values.std(ddof=BOOTSTRAP_SD_DDOF)),
            "Bootstrap_CI_Lower": float(np.quantile(values, 0.025)),
            "Bootstrap_CI_Upper": float(np.quantile(values, 0.975)),
            "P_Value": None,
            "Ensemble_ID": None,
        }
        seed_rows.append(common_fields)
        bootstrap_rows.append(
            {
                **common_fields,
                "Bootstrap_Replicate_Values": values.tolist(),
            }
        )
    return pd.DataFrame(seed_rows), pd.DataFrame(bootstrap_rows)


def build_all_paired_comparisons(
    *,
    descriptors: Mapping[str, ModelDescriptor],
    ledgers: Mapping[str, pd.DataFrame],
    replicate_count: int = BOOTSTRAP_REPLICATES,
    divergent_identities: set[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    by_identity = dict(descriptors)
    divergent = set(divergent_identities or ())
    seed_rows: list[pd.DataFrame] = []
    bootstrap_rows: list[pd.DataFrame] = []
    unavailable: dict[tuple[str, str, str], dict[str, Any]] = {}
    for seed in FINAL_SEEDS:
        pairs = [
            (
                by_identity[f"fusion:rolling:{seed}"],
                by_identity[f"fusion:rf_distill:{seed}"],
            )
        ]
        for parent in ("rolling", "rf_distill"):
            parent_descriptor = by_identity[f"fusion:{parent}:{seed}"]
            for tower in KNOCKOUT_TOWERS:
                pairs.append(
                    (
                        parent_descriptor,
                        by_identity[
                            f"fusion:{parent}_knockout_{tower}:{seed}"
                        ],
                    )
                )
        for left, right in pairs:
            basis = _validate_pair(left, right)
            missing = {
                identity
                for identity in (left.model_identity, right.model_identity)
                if identity in divergent
            }
            if missing:
                key = (left.model_identity.rsplit(":", 1)[0],
                       right.model_identity.rsplit(":", 1)[0], basis)
                record = unavailable.setdefault(
                    key,
                    {
                        "Left_Model_Group": key[0],
                        "Right_Model_Group": key[1],
                        "Pairing_Basis": basis,
                        "planned_seeds": set(),
                        "divergent_model_identities": set(),
                    },
                )
                record["planned_seeds"].add(int(seed))
                record["divergent_model_identities"].update(missing)
                continue
            if left.model_identity not in ledgers or right.model_identity not in ledgers:
                raise ArtifactError(
                    "Paired comparison is missing a non-divergent completed ledger."
                )
            seed_frame, bootstrap_frame = paired_bootstrap(
                left=left,
                right=right,
                left_ledger=ledgers[left.model_identity],
                right_ledger=ledgers[right.model_identity],
                replicate_count=replicate_count,
                bootstrap_seed=BOOTSTRAP_SEED,
            )
            seed_rows.append(seed_frame)
            bootstrap_rows.append(bootstrap_frame)
    per_seed = (
        pd.concat(seed_rows, ignore_index=True)
        if seed_rows
        else pd.DataFrame()
    )
    summary_rows = []
    dimensions = [
        "Left_Model_Identity",
        "Right_Model_Identity",
        "Metric",
        "Pairing_Basis",
        "Comparison_Type",
        "Delta_Definition",
    ]
    # Strip numeric seed suffix so five matched seed rows form one comparison.
    if seed_rows:
        per_seed["Left_Model_Group"] = per_seed["Left_Model_Identity"].str.rsplit(
            ":", n=1
        ).str[0]
        per_seed["Right_Model_Group"] = per_seed["Right_Model_Identity"].str.rsplit(
            ":", n=1
        ).str[0]
        valid_per_seed = per_seed.loc[
            per_seed["Comparison_Type"] == "lineage_valid_paired"
        ]
        for key, group in valid_per_seed.groupby(
            ["Left_Model_Group", "Right_Model_Group", "Metric", "Pairing_Basis"],
            sort=True,
        ):
            seeds = sorted(group["Left_Seed"].astype(int).tolist())
            if seeds != list(FINAL_SEEDS):
                continue
            deltas = group["Per_Seed_Delta"].to_numpy(dtype=np.float64)
            summary_rows.append(
                {
                    "Left_Model_Group": key[0],
                    "Right_Model_Group": key[1],
                    "Metric": key[2],
                    "Pairing_Basis": key[3],
                    "Comparison_Type": "five_seed_summary_of_lineage_valid_paired_differences",
                    "Matched_Seed_Count": 5,
                    "Matched_Seeds": json.dumps(list(FINAL_SEEDS)),
                    "Mean_Seed_Delta": float(deltas.mean()),
                    "Sample_SD_Seed_Delta": float(deltas.std(ddof=1)),
                    "P_Value": None,
                }
            )
    status_rows = []
    valid_by_group: dict[tuple[str, str, str], set[int]] = {}
    if seed_rows:
        valid = per_seed.loc[per_seed["Comparison_Type"] == "lineage_valid_paired"]
        for key, group in valid.groupby(
            ["Left_Model_Group", "Right_Model_Group", "Pairing_Basis"],
            sort=True,
        ):
            valid_by_group[key] = set(group["Left_Seed"].astype(int))
    for key, record in sorted(unavailable.items()):
        status_rows.append(
            {
                "Left_Model_Group": record["Left_Model_Group"],
                "Right_Model_Group": record["Right_Model_Group"],
                "Metric": None,
                "Pairing_Basis": record["Pairing_Basis"],
                "Comparison_Type": "unavailable_numerical_divergence",
                "Comparison_Status": "incomplete_due_to_numerical_divergence",
                "Planned_Paired_Seed_Count": len(FINAL_SEEDS),
                "Matched_Seed_Count": len(
                    valid_by_group.get(key, set())
                ),
                "Matched_Seeds": json.dumps(
                    sorted(valid_by_group.get(key, set()))
                ),
                "Missing_Seeds": json.dumps(
                    sorted(set(FINAL_SEEDS) - valid_by_group.get(key, set()))
                ),
                "Divergent_Model_Identities": json.dumps(
                    sorted(record["divergent_model_identities"])
                ),
                "Per_Seed_Delta": None,
                "P_Value": None,
                "Paired": True,
            }
        )
    if seed_rows:
        records = per_seed.to_dict(orient="records")
        records.extend(summary_rows)
        records.extend(status_rows)
        per_seed = pd.DataFrame(records)
    else:
        per_seed = pd.DataFrame(status_rows)
    return (
        per_seed,
        (
            pd.concat(bootstrap_rows, ignore_index=True)
            if bootstrap_rows
            else pd.DataFrame(
                columns=[
                    "Left_Model_Identity",
                    "Right_Model_Identity",
                    "Metric",
                    "Comparison_Type",
                    "Bootstrap_Seed",
                    "Bootstrap_Replicate_Count",
                    "Bootstrap_Grouping",
                    "Bootstrap_SD_DDOF",
                    "Corridor_Bootstrap_Plan_Hash",
                    "Bootstrap_Replicate_Values",
                ]
            )
        ),
    )


def build_unpaired_comparisons(seed_summary: pd.DataFrame) -> pd.DataFrame:
    """Between-family summaries only; numeric seed IDs never imply pairing."""
    if seed_summary.empty:
        return pd.DataFrame(
            columns=[
                "Comparison_Type",
                "Paired",
                "Left_Model_Group",
                "Right_Model_Group",
                "Metric",
            ]
        )
    primary = (
        seed_summary["Primary_Result"].astype(bool)
        if "Primary_Result" in seed_summary
        else pd.Series(True, index=seed_summary.index)
    )
    allowed_groups = {
        "learned_principal_model",
        "learned_comparison_model",
        "deterministic_naive_baseline",
    }
    group = (
        seed_summary["Model_Group"]
        if "Model_Group" in seed_summary
        else pd.Series("learned_comparison_model", index=seed_summary.index)
    )
    selected = seed_summary.loc[primary & group.isin(allowed_groups)].copy()
    if "Status" in selected:
        selected = selected.loc[selected["Status"].astype(str) == "complete"]
    if "Mean" in selected:
        selected = selected.loc[np.isfinite(selected["Mean"].to_numpy(dtype=float))]
    if selected.empty:
        return pd.DataFrame(
            columns=[
                "Comparison_Type", "Paired", "Left_Model_Group",
                "Right_Model_Group", "Metric",
            ]
        )
    dimensions = [
        column
        for column in (
            "Metric_Domain",
            "Eval_Set",
            "Metric_Level",
            "Truth_Source",
            "Aggregation",
            "Year",
            "Metric",
        )
        if column in selected
    ]
    rows = []
    for dimension_key, frame in selected.groupby(
        dimensions, sort=True, dropna=False
    ):
        if not isinstance(dimension_key, tuple):
            dimension_key = (dimension_key,)
        dimension_values = dict(zip(dimensions, dimension_key))
        records = frame.to_dict(orient="records")
        for left, right in itertools.combinations(records, 2):
            left_id = (left["Model_Family"], left["Condition"])
            right_id = (right["Model_Family"], right["Condition"])
            if left_id[0] == right_id[0]:
                continue
            deterministic = (
                left["Seed_Invariant"] or right["Seed_Invariant"]
            )
            rows.append(
                {
                    **dimension_values,
                    "Left_Model_Group": f"{left_id[0]}:{left_id[1]}",
                    "Right_Model_Group": f"{right_id[0]}:{right_id[1]}",
                    "Left_Mean": left["Mean"],
                    "Left_Sample_SD": left["Sample_SD"],
                    "Right_Mean": right["Mean"],
                    "Right_Sample_SD": right["Sample_SD"],
                    "Comparison_Type": (
                        "fixed_deterministic_reference"
                        if deterministic
                        else "unpaired_between_family"
                    ),
                    "Paired": False,
                    "Deterministic_Reused": bool(deterministic),
                    "Paired_Seed_Delta": None,
                    "P_Value": None,
                }
            )
    return pd.DataFrame(rows)
