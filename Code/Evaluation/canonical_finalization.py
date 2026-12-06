"""Canonical evaluation/finalization path backed by vectorized sufficient statistics."""
from __future__ import annotations

import re
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from Scientific_Protocol.methodology_artifacts import ArtifactError
from Evaluation.flow import canonical_log_to_flow, FlowReconstructionError
from Metrics.core import (
    EVALUATION_SET_ORDER,
    calculate_all_results,
    calculate_comparable_mass_results,
    calculate_world_total_results,
)
from Evaluation.bootstrap import (
    BOOTSTRAP_METRICS,
    CorridorSufficientStatistics,
    bootstrap_count_matrix,
    paired_bootstrap_vectorized,
    run_pairwise_statistics,
)
from Evaluation.aggregation import aggregate_seed_metrics
from Evaluation.comparisons import build_unpaired_comparisons
from Comparison.contracts import FINAL_SEEDS, OUTER_TEST_YEARS, SURGE_THRESHOLD


PAIR_KEY_COLUMNS = ("target_year", "source_idx", "destination_idx")
TRUTH_COLUMNS = ("true_flow", "true_log", "previous_log")
ELIGIBILITY_COLUMN = "eligible"


def _column_aliases(frame: pd.DataFrame) -> pd.DataFrame:
    aliases = {
        "year": "target_year",
        "Year": "target_year",
        "source_index": "source_idx",
        "Source_Index": "source_idx",
        "destination_index": "destination_idx",
        "Destination_Index": "destination_idx",
        "True_Flow": "true_flow",
        "True_Log": "true_log",
        "Target_Observed": "target_observed",
        "Predicted_Flow": "predicted_flow",
        "Predicted_Log_Flow": "predicted_log",
        "Pred_Log": "predicted_log",
        "Pred_Flow": "predicted_flow",
        "Prev_Log": "previous_log",
        "Corridor": "corridor",
        "Eligible": "eligible",
        "Eligibility": "eligible",
        "Per_Corridor_Eval_Eligible": "eligible",
        "Destination": "destination",
        "World_Total": "world_total",
        "World_Total_Available": "world_total_available",
        "Inference_Eligible": "inference_eligible",
        "World_Mass_Eval_Eligible": "world_mass_eval_eligible",
        "Mass_Truth": "mass_truth",
        "Mass_Truth_Available": "mass_truth_available",
        "Mass_Truth_Source": "mass_truth_source",
        "Mass_Prediction_Eligible": "mass_prediction_eligible",
        "Mass_Prediction_Mask_Type": "mass_prediction_mask_type",
        "Expected_Corridor_Count": "expected_corridor_count",
        "Observed_Expected_Corridor_Count": "observed_expected_corridor_count",
        "Missing_Expected_Corridor_Count": "missing_expected_corridor_count",
        "Expected_Bilateral_Corridor": "expected_bilateral_corridor",
        "Current_Year_Observed_Country": "current_year_observed_country",
        "Current_Year_Observed_Corridor_Count": "current_year_observed_corridor_count",
        "Used_Recursive_Lag": "used_recursive_lag",
        "Destination_Reporting_Complete": "destination_reporting_complete",
        "Inference_Status": "inference_status",
        "Prev_Lag_Source": "previous_lag_source",
    }
    value = frame.copy()
    for source, destination in aliases.items():
        if source in value and destination not in value:
            value[destination] = value[source]
    if "eligible" not in value:
        value["eligible"] = True
    if "previous_log" not in value and "previous_flow" in value:
        value["previous_log"] = np.log1p(
            value["previous_flow"].to_numpy(dtype=np.float64)
        )
    return value


def _canonical_frame(frame: pd.DataFrame, *, context: str) -> pd.DataFrame:
    """Normalize one ledger to canonical metric columns and flow units."""
    value = _column_aliases(frame)
    required = {
        "target_year", "source_idx", "destination_idx", "corridor",
        "true_log", "predicted_log", "previous_log",
    }
    missing = sorted(required - set(value))
    if missing:
        raise ArtifactError(f"Scored ledger lacks metric fields: {missing}")
    eligible = value["eligible"].astype(bool).to_numpy()
    predicted_log = value["predicted_log"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(predicted_log)):
        raise ArtifactError(f"{context}: required prediction log contains non-finite values.")
    prediction_flow = np.full(len(value), np.nan, dtype=np.float64)
    truth_flow = np.full(len(value), np.nan, dtype=np.float64)
    try:
        prediction_flow[:] = canonical_log_to_flow(
            predicted_log, context=f"{context} prediction",
        )
        truth_flow[eligible] = canonical_log_to_flow(
            value.loc[eligible, "true_log"].to_numpy(dtype=np.float64),
            context=f"{context} truth",
        )
    except FlowReconstructionError as exc:
        raise ArtifactError(str(exc)) from exc
    if "predicted_flow" in value:
        supplied = value["predicted_flow"].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(supplied)):
            raise ArtifactError(f"{context}: supplied predicted_flow contains non-finite values.")
        if not np.allclose(supplied, prediction_flow, rtol=1e-12, atol=1e-12):
            raise ArtifactError(
                f"{context}: supplied predicted_flow disagrees with canonical log-to-flow."
            )
    if "true_flow" in value:
        supplied_truth = value.loc[eligible, "true_flow"].to_numpy(dtype=np.float64)
        if not np.allclose(
            supplied_truth, truth_flow[eligible], rtol=1e-12, atol=1e-12, equal_nan=True
        ):
            raise ArtifactError(
                f"{context}: supplied true_flow disagrees with canonical log-to-flow."
            )
    value = value.copy()
    value["predicted_flow"] = prediction_flow
    value["true_flow"] = truth_flow
    return value


def validate_exact_scored_observation_universe(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    truth_columns: Sequence[str] = TRUTH_COLUMNS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Require identical scored rows, not merely identical corridor names."""
    left_value = _column_aliases(left)
    right_value = _column_aliases(right)
    required = {*PAIR_KEY_COLUMNS, *truth_columns, "corridor"}
    for label, frame in (("left", left_value), ("right", right_value)):
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ArtifactError(f"{label} scored ledger lacks exact-pair fields: {missing}")
        if frame.duplicated(list(PAIR_KEY_COLUMNS)).any():
            raise ArtifactError(f"{label} scored ledger has duplicate observation keys.")
    left_sorted = left_value.sort_values(list(PAIR_KEY_COLUMNS), kind="mergesort").reset_index(drop=True)
    right_sorted = right_value.sort_values(list(PAIR_KEY_COLUMNS), kind="mergesort").reset_index(drop=True)
    compare_columns = [*PAIR_KEY_COLUMNS, *truth_columns, "corridor"]
    compare_columns.append(ELIGIBILITY_COLUMN)
    if not left_sorted[compare_columns].equals(right_sorted[compare_columns]):
        raise ArtifactError(
            "Paired comparison rejected: scored observation universes differ in year/row/truth coverage."
        )
    return left_sorted, right_sorted


def _sufficient_statistics(frame: pd.DataFrame, *, surge_threshold: float) -> CorridorSufficientStatistics:
    value = _canonical_frame(frame, context="evaluation")
    value = value.loc[value["eligible"].astype(bool)].copy()
    required = {
        "corridor", "true_flow", "predicted_flow", "true_log", "predicted_log", "previous_log",
    }
    missing = sorted(required - set(value))
    if missing:
        raise ArtifactError(f"Scored ledger lacks metric fields: {missing}")
    return CorridorSufficientStatistics.from_arrays(
        corridor=value["corridor"].astype(str).to_numpy(),
        true_flow=value["true_flow"].to_numpy(dtype=np.float64),
        predicted_flow=value["predicted_flow"].to_numpy(dtype=np.float64),
        true_log=value["true_log"].to_numpy(dtype=np.float64),
        predicted_log=value["predicted_log"].to_numpy(dtype=np.float64),
        previous_log=value["previous_log"].to_numpy(dtype=np.float64),
        surge_threshold=float(surge_threshold),
    )


def _point_metrics(stats: CorridorSufficientStatistics) -> dict[str, float]:
    values = stats.metrics(np.ones((1, len(stats.clusters)), dtype=np.int64))
    return {
        name: float(value[0]) if np.isfinite(value[0]) else float("nan")
        for name, value in values.items()
    }


def _metric_rows_by_dimension(
    frame: pd.DataFrame, *, dimension: str, surge_threshold: float,
) -> list[dict[str, Any]]:
    rows = []
    for value, group in frame.groupby(dimension, sort=True):
        if "eligible" in group and not group["eligible"].astype(bool).any():
            continue
        metrics = _point_metrics(_sufficient_statistics(group, surge_threshold=surge_threshold))
        rows.append({dimension: value, **metrics})
    return rows


def _destination_totals(frame: pd.DataFrame) -> list[dict[str, Any]]:
    value = _canonical_frame(frame, context="destination totals")
    value = value.loc[value["eligible"].astype(bool)].copy()
    rows = []
    for destination, group in value.groupby("destination_idx", sort=True):
        true_total = float(group["true_flow"].sum())
        predicted_total = float(group["predicted_flow"].sum())
        rows.append({
            "destination_idx": int(destination),
            "true_total": true_total,
            "predicted_total": predicted_total,
            "signed_error": predicted_total - true_total,
            "absolute_error": abs(predicted_total - true_total),
            "comparable_mass": float(group["comparable_mass"].sum())
            if "comparable_mass" in group else None,
            "row_count": int(len(group)),
        })
    return rows


def _safe_model_slug(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(model_id)).strip("_") or "model"


def _scientific_frame(frame: pd.DataFrame, model_id: str) -> tuple[pd.DataFrame, str]:
    value = _canonical_frame(frame, context=f"{model_id} evaluation")
    slug = _safe_model_slug(model_id)
    result = pd.DataFrame(
        {
            "Year": value["target_year"].to_numpy(),
            "Source_Index": value["source_idx"].to_numpy(),
            "Destination_Index": value["destination_idx"].to_numpy(),
            "Destination": value.get(
                "destination", value["destination_idx"].astype(str)
            ).to_numpy(),
            "Corridor": value["corridor"].astype(str).to_numpy(),
            "True_Flow": value["true_flow"].to_numpy(dtype=np.float64),
            "True_Log": value["true_log"].to_numpy(dtype=np.float64),
            "Target_Observed": value.get(
                "target_observed", pd.Series(False, index=value.index)
            ).astype(bool).to_numpy(),
            "Prev_Flow": canonical_log_to_flow(
                value["previous_log"].to_numpy(dtype=np.float64),
                context=f"{model_id} previous reference",
            ),
            "Prev_Log": value["previous_log"].to_numpy(dtype=np.float64),
            f"Pred_Flow_{slug}": value["predicted_flow"].to_numpy(dtype=np.float64),
            f"Pred_Log_{slug}": value["predicted_log"].to_numpy(dtype=np.float64),
            "Per_Corridor_Eval_Eligible": value["eligible"].astype(bool).to_numpy(),
            "Used_Recursive_Lag": value.get(
                "used_recursive_lag", pd.Series(False, index=value.index)
            ).astype(bool).to_numpy(),
        }
    )
    optional = {
        "world_total": "World_Total",
        "world_total_available": "World_Total_Available",
        "inference_eligible": "Inference_Eligible",
        "world_mass_eval_eligible": "World_Mass_Eval_Eligible",
        "mass_truth": "Mass_Truth",
        "mass_truth_available": "Mass_Truth_Available",
        "mass_truth_source": "Mass_Truth_Source",
        "mass_prediction_eligible": "Mass_Prediction_Eligible",
        "mass_prediction_mask_type": "Mass_Prediction_Mask_Type",
        "expected_corridor_count": "Expected_Corridor_Count",
        "observed_expected_corridor_count": "Observed_Expected_Corridor_Count",
        "missing_expected_corridor_count": "Missing_Expected_Corridor_Count",
        "expected_bilateral_corridor": "Expected_Bilateral_Corridor",
        "current_year_observed_country": "Current_Year_Observed_Country",
        "current_year_observed_corridor_count": "Current_Year_Observed_Corridor_Count",
        "destination_reporting_complete": "Destination_Reporting_Complete",
        "inference_status": "Inference_Status",
        "previous_lag_source": "Prev_Lag_Source",
    }
    for source, destination in optional.items():
        if source in value:
            result[destination] = value[source].to_numpy()
    return result, slug


def _seed_group(model_id: str) -> tuple[str, int | None]:
    match = re.search(r"(?:^|[:_])seed(?:_|:)?(\d+)$", str(model_id))
    if match is None:
        match = re.search(r"(?:^|[:_])(101|202|303|404|505)$", str(model_id))
    if match is None:
        return str(model_id), None
    return str(model_id)[: match.start()].rstrip(":_"), int(match.group(1))


def _coverage_summary(
    model_id: str,
    condition_coverage: Mapping[str, Any] | None,
    available_years: Iterable[int],
) -> dict[str, Any]:
    """Normalize rolling coverage into an explicit publication status."""
    record = (condition_coverage or {}).get(str(model_id))
    if not isinstance(record, Mapping):
        years = sorted({int(year) for year in available_years})
        return {
            "status": "complete",
            "planned_years": years,
            "evaluated_years": years,
            "divergent_years": [],
            "horizon_complete": True,
        }
    planned = record.get("planned_years", record.get("planned_target_years", ()))
    evaluated = record.get("evaluated_years", record.get("evaluated_target_years", ()))
    divergent = record.get("divergent_years", record.get("divergent_target_years", ()))
    planned_years = sorted({int(year) for year in planned})
    evaluated_years = sorted({int(year) for year in evaluated})
    divergent_years = sorted({int(year) for year in divergent})
    incomplete = (
        bool(divergent_years)
        or record.get("horizon_complete") is False
        or str(record.get("status", "")).lower()
        in {"incomplete", "numerical_divergence", "incomplete_horizon_coverage"}
        or set(evaluated_years) | set(divergent_years) != set(planned_years)
    )
    return {
        "status": (
            "unavailable_incomplete_horizon_numerical_divergence"
            if incomplete and divergent_years
            else "unavailable_incomplete_horizon"
            if incomplete
            else "complete"
        ),
        "planned_years": planned_years,
        "evaluated_years": evaluated_years,
        "divergent_years": divergent_years,
        "horizon_complete": not incomplete,
    }


def _validate_coverage_inventory(
    model_id: str,
    frame: pd.DataFrame,
    condition_coverage: Mapping[str, Any] | None,
) -> None:
    """Fail closed when declared rolling coverage disagrees with a ledger."""
    record = (condition_coverage or {}).get(str(model_id))
    if not isinstance(record, Mapping):
        return
    actual = sorted({int(year) for year in frame["target_year"].dropna().tolist()})
    planned_raw = record.get("planned_years", record.get("planned_target_years"))
    evaluated_raw = record.get("evaluated_years", record.get("evaluated_target_years"))
    divergent_raw = record.get("divergent_years", record.get("divergent_target_years"))
    inventory = record.get("target_years")
    if planned_raw is None and isinstance(inventory, Sequence) and not isinstance(inventory, (str, bytes)):
        planned_raw = [item.get("target_year") for item in inventory if isinstance(item, Mapping)]
    if evaluated_raw is None and isinstance(inventory, Sequence) and not isinstance(inventory, (str, bytes)):
        evaluated_raw = [
            item.get("target_year") for item in inventory
            if isinstance(item, Mapping)
            and item.get("status", item.get("ensemble_status")) in {"evaluated", "constructed"}
        ]
    if divergent_raw is None and isinstance(inventory, Sequence) and not isinstance(inventory, (str, bytes)):
        divergent_raw = [
            item.get("target_year") for item in inventory
            if isinstance(item, Mapping)
            and item.get("status", item.get("ensemble_status")) in {
                "numerical_divergence", "not_constructed_constituent_divergence",
            }
        ]
    if planned_raw is None or evaluated_raw is None or divergent_raw is None:
        raise ArtifactError(f"Coverage inventory for {model_id} lacks planned/evaluated/divergent years.")
    planned = sorted({int(year) for year in planned_raw})
    evaluated = sorted({int(year) for year in evaluated_raw})
    divergent = sorted({int(year) for year in divergent_raw})
    if actual != evaluated:
        raise ArtifactError(
            f"Coverage inventory disagrees with ledger years for {model_id}: "
            f"ledger={actual}, declared_evaluated={evaluated}."
        )
    if not set(evaluated) <= set(planned) or not set(divergent) <= set(planned):
        raise ArtifactError(f"Coverage inventory has years outside its planned horizon for {model_id}.")
    if set(evaluated) & set(divergent):
        raise ArtifactError(f"Coverage inventory marks a year both evaluated and divergent for {model_id}.")
    if set(evaluated) | set(divergent) != set(planned):
        raise ArtifactError(
            f"Coverage inventory is incomplete for {model_id}; planned years must be evaluated or divergent."
        )


def _retain_year_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep only rows whose metric semantics are per target year."""
    if frame.empty:
        return frame.copy()
    keep = np.ones(len(frame), dtype=bool)
    if "Aggregation" in frame:
        keep &= frame["Aggregation"].astype(str).eq("Year").to_numpy()
    if "Metric_Level" in frame:
        keep &= frame["Metric_Level"].astype(str).isin({"GlobalYear"}).to_numpy()
    if "Year" in frame:
        keep &= ~frame["Year"].astype(str).isin({"All", "2019-2023"}).to_numpy()
    return frame.loc[keep].reset_index(drop=True)


def _seed_metadata_group(
    model_id: str,
    metadata: Mapping[str, Any] | None,
) -> tuple[str, int | None, bool]:
    """Resolve seed grouping only from explicit family/condition metadata."""
    if not isinstance(metadata, Mapping):
        return "", None, False
    family = str(metadata.get("family", ""))
    condition = str(metadata.get("condition", "default"))
    if not family:
        return "", None, False
    if bool(metadata.get("seed_invariant", False)):
        return str(metadata.get("model_group", f"{family}:{condition}")), None, True
    if "seed" not in metadata or metadata.get("seed") is None:
        return str(metadata.get("model_group", f"{family}:{condition}")), None, False
    try:
        seed = int(metadata["seed"])
    except (TypeError, ValueError) as exc:
        raise ArtifactError(f"Model metadata has a non-integral seed for {model_id}.") from exc
    return str(metadata.get("model_group", f"{family}:{condition}")), seed, False


def _model_group_from_role(metadata: Mapping[str, Any]) -> str:
    role = str(metadata.get("role", ""))
    if role == "knockout":
        return "controlled_ablation"
    explicit = metadata.get("model_group")
    if explicit is not None:
        return str(explicit)
    return {
        "principal": "learned_principal_model",
        "knockout": "controlled_ablation",
        "comparison": "learned_comparison_model",
        "deterministic": "deterministic_naive_baseline",
    }.get(role, "")


def _seed_metric_frames(
    scientific_tables: Mapping[str, Mapping[str, Any]],
    model_metadata: Mapping[str, Mapping[str, Any]],
) -> list[pd.DataFrame]:
    """Attach seed and model metadata to each published metric domain.

    Args:
        scientific_tables: Published tables by model and metric domain.
        model_metadata: Explicit family, condition, and seed metadata by model.

    Returns:
        Table frames ready for model-family and seed aggregation.

    Raises:
        ArtifactError: If a model lacks the required publication metadata.
    """
    # 1. Define the metric tables eligible for seed aggregation.
    frames: list[pd.DataFrame] = []
    table_specs = (
        ("bilateral", "bilateral", "bilateral"),
        ("world", "world", "world"),
        ("comparable_mass", "comparable_mass", "comparable_mass"),
    )
    # 2. Attach the model identity and published outcome metadata to each table.
    for model_id, tables in scientific_tables.items():
        metadata = model_metadata.get(str(model_id))
        if not isinstance(metadata, Mapping):
            raise ArtifactError(f"Result metadata is required for {model_id}.")
        group, seed, seed_invariant = _seed_metadata_group(str(model_id), metadata)
        if seed is None and not seed_invariant:
            continue
        family = str(metadata["family"])
        condition = str(metadata.get("condition", "default"))
        role = str(metadata["role"])
        if role == "secondary_ensemble":
            continue
        model_group = _model_group_from_role(metadata)
        if not model_group:
            raise ArtifactError(f"Result metadata lacks an explicit model group for {model_id}.")
        if "primary_result" in metadata:
            if not isinstance(metadata["primary_result"], bool):
                raise ArtifactError(f"Result metadata has a non-boolean primary_result for {model_id}.")
            primary_result = metadata["primary_result"]
        elif role == "deterministic":
            raise ArtifactError(
                f"Deterministic result metadata must explicitly declare primary_result for {model_id}."
            )
        else:
            primary_result = (
                role != "secondary_ensemble"
                and metadata.get("mathematically_equivalent_to") is None
            )
        common = {
            "Model_Family": family,
            "Condition": condition,
            "Role": role,
            "Model_Group": model_group,
            "Model_Seed": None if seed_invariant else seed,
            "Seed_Invariant": seed_invariant,
            "Model_Identity": str(model_id),
            "Primary_Result": primary_result,
            "Mathematically_Equivalent_To": metadata.get(
                "mathematically_equivalent_to"
            ),
            "Artifact_Kind": (
                "deterministic_rule_spec" if role == "deterministic"
                else str(metadata.get("artifact_kind", "learned_checkpoint"))
            ),
        }
        for table_name, domain, default_eval_set in table_specs:
            domain_tables = tables.get(table_name)
            if domain == "bilateral" and isinstance(domain_tables, list):
                table = domain_tables
            elif isinstance(domain_tables, Mapping):
                table = domain_tables.get("metrics")
            else:
                table = None
            if not isinstance(table, list) or not table:
                continue
            value = pd.DataFrame(table)
            if value.empty:
                continue
            value["Metric_Domain"] = domain
            if domain == "world":
                if "Eval_Set" not in value:
                    value["Eval_Set"] = default_eval_set
            value = value.assign(**common)
            frames.append(value)
    return frames


def _seed_aggregates(
    per_model: Mapping[str, Mapping[str, Any]],
    condition_coverage: Mapping[str, Any] | None = None,
    model_metadata: Mapping[str, Mapping[str, Any]] | None = None,
    scientific_tables: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    metadata = model_metadata or {}
    grouped: dict[
        tuple[str, str, str], list[tuple[int | None, str, Mapping[str, Any], bool]]
    ] = {}
    for model_id, record in metadata.items():
        group, seed, seed_invariant = _seed_metadata_group(str(model_id), record)
        if not group or seed_invariant:
            continue
        family = str(record.get("family", ""))
        condition = str(record.get("condition", "default"))
        coverage_key = (family, condition, group)
        grouped.setdefault(coverage_key, []).append(
            (seed, str(model_id), record, seed_invariant)
        )
    rows: list[dict[str, Any]] = []
    metric_frames = _seed_metric_frames(scientific_tables or {}, metadata)
    if metric_frames:
        aggregate = aggregate_seed_metrics(metric_frames, allow_incomplete=True)
        rows.extend(aggregate.to_dict(orient="records"))
    coverage_rows: list[dict[str, Any]] = []
    for (family, condition, group), members in sorted(grouped.items()):
        seeds = sorted(int(seed) for seed, _model_id, _record, _ in members if seed is not None)
        if any(seed not in FINAL_SEEDS for seed in seeds):
            raise ArtifactError(f"{family}/{condition}/{group} contains a seed outside the locked inventory.")
        if len(seeds) != len(set(seeds)):
            raise ArtifactError(f"{family}/{condition}/{group} contains duplicate seed identities.")

        def coverage_for(model_id: str) -> Mapping[str, Any] | None:
            value = (condition_coverage or {}).get(model_id)
            return value if isinstance(value, Mapping) else None

        def horizon_is_incomplete(value: Mapping[str, Any] | None) -> bool:
            if value is None:
                return False
            if value.get("horizon_complete") is False:
                return True
            status = str(value.get("status", value.get("trajectory_status", "")))
            if status in {
                "numerical_divergence",
                "incomplete_horizon",
                "incomplete_horizon_coverage",
            }:
                return True
            planned_years = value.get("planned_years", value.get("planned_target_years"))
            evaluated_years = value.get("evaluated_years", value.get("evaluated_target_years"))
            if planned_years is not None and evaluated_years is not None:
                try:
                    return set(map(int, planned_years)) != set(map(int, evaluated_years))
                except (TypeError, ValueError):
                    return True
            return False

        incomplete_models = sorted(
            model_id for _seed, model_id, _record, _ in members
            if horizon_is_incomplete(coverage_for(model_id))
        )
        observed = sorted(set(seeds))
        incomplete_horizon = {
            int(seed)
            for seed, model_id, _record, _ in members
            if seed is not None and model_id in incomplete_models
        }
        divergent_seeds = {
            int(seed)
            for seed, model_id, _record, _ in members
            if seed is not None
            and coverage_for(model_id) is not None
            and (
                coverage_for(model_id).get("divergent_years")
                or coverage_for(model_id).get("divergent_target_years")
                or str(coverage_for(model_id).get("status", "")) == "numerical_divergence"
            )
        }
        incomplete_horizon.update(divergent_seeds)
        planned_seeds = list(FINAL_SEEDS)
        complete_horizon_seeds = sorted(set(observed) - incomplete_horizon)
        missing_seeds = sorted(set(planned_seeds) - set(observed))
        def is_locked_outer_horizon(value: Mapping[str, Any] | None) -> bool:
            if value is None:
                return False
            planned_years = value.get("planned_target_years", value.get("planned_years"))
            if planned_years is None:
                return False
            try:
                return set(map(int, planned_years)) == set(OUTER_TEST_YEARS)
            except (TypeError, ValueError):
                return False

        strict_seed_inventory = condition_coverage is not None and (
            any(
                is_locked_outer_horizon(coverage_for(model_id))
                for _seed, model_id, _record, _ in members
            ) and all(
                "model_group" in record
                for _seed, _model_id, record, _ in members
            )
            or any(
                isinstance(coverage_for(model_id), Mapping)
                and "planned_seeds" in coverage_for(model_id)
                for _seed, model_id, _record, _ in members
            )
        )
        if strict_seed_inventory and observed and missing_seeds:
            raise ArtifactError(
                f"{family}/{condition}/{group} is missing ordinary seeds {missing_seeds}; "
                "rolling finalization fails closed."
            )
        complete = not incomplete_models and observed == planned_seeds
        coverage_rows.append({
            "model_group": group,
            "Model_Group": group,
            "Model_Family": family,
            "Condition": condition,
            "Role": str(members[0][2].get("role", "")),
            "seed_coverage_key": {
                "family": family,
                "condition": condition,
                "model_group": group,
            },
            "status": "complete" if complete else (
                "incomplete_horizon_coverage" if incomplete_models else "incomplete_seed_set"
            ),
            "Status": "complete" if complete else "incomplete_seed_coverage",
            "planned_seeds": planned_seeds,
            "present_seeds": observed,
            "complete_horizon_seeds": complete_horizon_seeds,
            "incomplete_horizon_seeds": sorted(incomplete_horizon),
            "incomplete_horizon_seed_count": len(incomplete_horizon),
            "present_seed_count": len(observed),
            "complete_horizon_seed_count": len(complete_horizon_seeds),
            "observed_seeds": observed,
            "planned_seed_count": len(planned_seeds),
            "observed_seed_count": len(observed),
            "presence_coverage": float(len(observed) / len(planned_seeds)),
            "coverage": float(len(complete_horizon_seeds) / len(planned_seeds)),
            "divergent_seed_count": len(divergent_seeds),
            "divergent_seeds": sorted(divergent_seeds),
            "incomplete_models": incomplete_models,
        })
    return coverage_rows + rows


def build_secondary_ensemble_ledgers(
    ledgers_by_seed: Mapping[int, pd.DataFrame],
    *,
    planned_seeds: Sequence[int] = (101, 202, 303, 404, 505),
    divergent_seeds: Iterable[int] = (),
    divergent_identities: Iterable[str] = (),
) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    """Construct exactly-five log-space ensembles or record explicit absence."""
    planned = tuple(int(seed) for seed in planned_seeds)
    if tuple(sorted(planned)) != (101, 202, 303, 404, 505):
        raise ArtifactError("Secondary ensemble plan must contain exactly five locked seeds.")
    divergent = {int(seed) for seed in divergent_seeds}
    divergent_identity_set = {str(identity) for identity in divergent_identities}
    missing = [seed for seed in planned if seed not in ledgers_by_seed]
    declared_divergent = sorted(seed for seed in missing if seed in divergent)
    ordinary_missing = sorted(seed for seed in missing if seed not in divergent)
    if ordinary_missing:
        raise ArtifactError(
            "Secondary ensemble is missing ordinary constituents: "
            f"{ordinary_missing}. Fail closed; no four-seed substitute is allowed."
        )
    if declared_divergent or divergent_identity_set:
        return None, {
            "ensemble_status": "not_constructed_constituent_divergence",
            "reason": "not_constructed_constituent_divergence",
            "missing_seeds": declared_divergent,
            "divergent_seeds": sorted(set(declared_divergent) | divergent),
            "divergent_identities": sorted(divergent_identity_set),
            "planned_seeds": list(planned),
            "primary_result": False,
        }
    if set(int(seed) for seed in ledgers_by_seed) != set(planned):
        raise ArtifactError("Secondary ensemble constituent inventory is not exactly five unique seeds.")
    keys = list(PAIR_KEY_COLUMNS)
    ordered = [
        _column_aliases(ledgers_by_seed[seed]).sort_values(keys, kind="mergesort").reset_index(drop=True)
        for seed in planned
    ]
    signature = [*keys, *TRUTH_COLUMNS, "corridor", ELIGIBILITY_COLUMN]
    for frame in ordered[1:]:
        if not ordered[0][signature].equals(frame[signature]):
            raise ArtifactError("Secondary ensemble constituents lack exact ledger parity.")
    result = ordered[0].copy()
    prediction = np.stack([frame["predicted_log"].to_numpy(dtype=np.float64) for frame in ordered])
    result["predicted_log"] = prediction.mean(axis=0)
    try:
        result["predicted_flow"] = canonical_log_to_flow(
            result["predicted_log"].to_numpy(dtype=np.float64),
            context="secondary ensemble",
        )
    except FlowReconstructionError as exc:
        raise ArtifactError(str(exc)) from exc
    return result, {
        "ensemble_status": "constructed",
        "planned_seeds": list(planned),
        "constituent_count": len(planned),
        "log_space_pointwise_mean": True,
        "primary_result": False,
        "not_used_for_selection": True,
    }


def _surge_classification_results(
    model_id: str,
    ledger: pd.DataFrame,
    condition_coverage: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Summarize direct surge decisions on the canonical observed-lag cohort.

    Args:
        model_id: Stable identity of the classifier.
        ledger: The classifier's sealed, scored rows from all evaluated years.
        condition_coverage: The run's declared per-model target-year coverage.

    Returns:
        Model summaries and the bilateral surge table for reporting.

    Raises:
        ArtifactError: If the ledger or declared coverage disagrees with the model contract.
    """
    from Tuning.surge_logistic import PROBABILITY_THRESHOLD, evaluate_surge_predictions

    # 1. Validate classifier rows and the calendar without reconstructing flow.
    required = {
        *PAIR_KEY_COLUMNS, "corridor", "eligible", "prediction_kind",
        "true_surge", "predicted_surge", "surge_probability",
    }
    missing = sorted(required - set(ledger))
    if missing:
        raise ArtifactError(f"{model_id}: scored classifier ledger lacks {missing}.")
    if set(ledger["prediction_kind"]) != {"surge_probability"} or ledger.duplicated(list(PAIR_KEY_COLUMNS)).any():
        raise ArtifactError(f"{model_id}: invalid classifier prediction kinds or duplicate observations.")
    probability = ledger["surge_probability"].to_numpy(dtype=np.float64)  # [N]
    if not ledger["predicted_surge"].isin([True, False]).all() or not np.array_equal(
        ledger["predicted_surge"].to_numpy(dtype=bool), probability >= PROBABILITY_THRESHOLD,
    ):
        raise ArtifactError(f"{model_id}: saved surge decisions disagree with their probabilities.")
    _validate_coverage_inventory(model_id, ledger, condition_coverage)
    coverage = _coverage_summary(model_id, condition_coverage, ledger["target_year"])

    # 2. Match the bilateral metric table's all-years and per-year semantics.
    names = {
        "surge_precision": "Surge_Precision",
        "surge_recall": "Surge_Recall",
        "surge_f1": "Surge_F1",
        "surge_count_true": "Surge_Count_True",
        "surge_count_predicted": "Surge_Count_Pred",
    }
    rows = []
    per_year = []
    global_metrics = None
    partitions = [(int(year), frame) for year, frame in ledger.groupby("target_year", sort=True)]
    if coverage["horizon_complete"]:
        partitions.insert(0, ("All", ledger))
    for year, frame in partitions:
        summary = evaluate_surge_predictions(frame)
        point = {name: summary[key] for key, name in names.items()}
        rows.append({
            "Eval_Set": "Global", "Aggregation": "All" if year == "All" else "Year",
            "Year": year, "Model": model_id, "N": summary["eligible_observed_lag_count"],
            "Surge_Threshold": SURGE_THRESHOLD, **point,
        })
        if year == "All":
            global_metrics = point
        else:
            per_year.append({"target_year": year, **point})
    return {
        "global": global_metrics,
        "global_status": coverage,
        "per_year": per_year,
        "per_corridor": [],
        "destination_totals": [],
        "row_count": len(ledger),
        "corridor_count": int(ledger["corridor"].nunique()),
        "condition_coverage": (condition_coverage or {}).get(model_id),
    }, {"bilateral": rows}


def finalize_evaluation(
    *,
    ledgers: Mapping[str, pd.DataFrame],
    surge_threshold: float,
    bootstrap_seed: int,
    bootstrap_repetitions: int,
    paired_model_pairs: Iterable[tuple[str, str]] = (),
    stats_n_jobs: int | None = None,
    condition_coverage: Mapping[str, Any] | None = None,
    divergence_inventory: Sequence[Mapping[str, Any]] = (),
    model_metadata: Mapping[str, Mapping[str, Any]] | None = None,
    require_full_domain_contract: bool = False,
) -> dict[str, Any]:
    """Produce scientific tables and paired statistics from sealed rolling results.

    Args:
        ledgers: Scored rows indexed by explicit model identity.
        surge_threshold: Log-change threshold for the surge event.
        bootstrap_seed: Seed for the existing paired corridor bootstrap.
        bootstrap_repetitions: Number of paired draws.
        paired_model_pairs: Prespecified pairs of flow forecasts.
        stats_n_jobs: Optional number of independent statistics workers.
        condition_coverage: Planned and evaluated years by model identity.
        divergence_inventory: Declared numerical divergence outcomes.
        model_metadata: Explicit outcome, family, condition, and seed identities.
        require_full_domain_contract: Require mass and world columns for flow ledgers.

    Returns:
        Publication tables, metric summaries, and comparison/coverage records.

    Raises:
        ArtifactError: If model ledgers or publication metadata are inconsistent.
    """
    # 1. Build each model's tables for the outcomes it predicts.
    if not ledgers:
        raise ArtifactError("Evaluation received no scored ledgers.")
    per_model: dict[str, Any] = {}
    scientific_tables: dict[str, Any] = {}
    for model_id, ledger in sorted(ledgers.items()):
        model = (model_metadata or {}).get(model_id, {})
        if model.get("prediction_kind") == "surge_probability":
            if surge_threshold != SURGE_THRESHOLD:
                raise ArtifactError("Classifier and flow surge metrics must use the same event threshold.")
            per_model[model_id], scientific_tables[model_id] = _surge_classification_results(
                model_id, ledger, condition_coverage,
            )
            continue
        value = _canonical_frame(ledger, context=str(model_id))
        _validate_coverage_inventory(str(model_id), value, condition_coverage)
        horizon_status = _coverage_summary(
            str(model_id), condition_coverage,
            value.loc[value["eligible"].astype(bool), "target_year"].tolist(),
        )
        incomplete_horizon = horizon_status["horizon_complete"] is False
        if require_full_domain_contract:
            required_domain = {
                "world_total", "world_total_available", "world_mass_eval_eligible",
                "inference_eligible", "mass_truth", "mass_truth_available",
                "mass_truth_source", "mass_prediction_eligible", "mass_prediction_mask_type",
                "expected_corridor_count", "observed_expected_corridor_count",
                "missing_expected_corridor_count", "expected_bilateral_corridor",
                "current_year_observed_country", "current_year_observed_corridor_count",
            }
            missing_domain = sorted(required_domain - set(value))
            if missing_domain:
                raise ArtifactError(
                    f"{model_id}: complete World/comparable ledger contract is missing {missing_domain}."
                )
        stats = _sufficient_statistics(value, surge_threshold=surge_threshold)
        scientific_frame, slug = _scientific_frame(value, str(model_id))
        bilateral = calculate_all_results(
            scientific_frame, [slug], threshold=float(surge_threshold),
            include_corridor_metrics=True,
        )
        world = None
        world_required = {
            "World_Total", "World_Total_Available", "Inference_Eligible",
            "World_Mass_Eval_Eligible",
        }
        if world_required & set(scientific_frame):
            if not world_required <= set(scientific_frame):
                raise ArtifactError(
                    f"{model_id}: incomplete World-total evaluation contract."
                )
            world = calculate_world_total_results(scientific_frame, [slug])
        comparable = None
        comparable_required = {
            "Mass_Truth", "Mass_Truth_Available", "Mass_Truth_Source",
            "Mass_Prediction_Eligible", "Mass_Prediction_Mask_Type",
            "Expected_Corridor_Count", "Observed_Expected_Corridor_Count",
            "Missing_Expected_Corridor_Count", "Expected_Bilateral_Corridor",
            "Current_Year_Observed_Country", "Current_Year_Observed_Corridor_Count",
        }
        if comparable_required & set(scientific_frame):
            if not comparable_required <= set(scientific_frame):
                raise ArtifactError(
                    f"{model_id}: incomplete comparable-mass evaluation contract."
                )
            comparable = calculate_comparable_mass_results(scientific_frame, [slug])
        published_bilateral_metrics = (
            _retain_year_rows(bilateral["metrics"])
            if incomplete_horizon else bilateral["metrics"]
        )
        published_bilateral_diagnostics = (
            _retain_year_rows(bilateral["diagnostics"])
            if incomplete_horizon else bilateral["diagnostics"]
        )
        published_corridor_metrics = (
            bilateral["corridor_metrics"].iloc[0:0].copy()
            if incomplete_horizon else bilateral["corridor_metrics"]
        )
        published_destination_diagnostics = (
            _retain_year_rows(bilateral["destination_total_diagnostics"])
            if incomplete_horizon else bilateral["destination_total_diagnostics"]
        )
        global_rows = published_bilateral_metrics.loc[
            (published_bilateral_metrics["Eval_Set"] == "Global")
            & (published_bilateral_metrics["Aggregation"] == "All")
        ] if not published_bilateral_metrics.empty else published_bilateral_metrics
        destination_aggregate = (
            global_rows.iloc[0].to_dict() if not global_rows.empty else {}
        )
        if incomplete_horizon:
            destination_aggregate = {}
        published_world = None
        if world is not None:
            published_world = {
                name: (
                    _retain_year_rows(table)
                    if incomplete_horizon and name == "metrics" else table
                )
                for name, table in world.items()
            }
        published_comparable = None
        if comparable is not None:
            published_comparable = {
                name: (
                    _retain_year_rows(table)
                    if incomplete_horizon and name in {"metrics", "global_by_year"}
                    else table
                )
                for name, table in comparable.items()
            }
        per_model[str(model_id)] = {
            "global": None if incomplete_horizon else _point_metrics(stats),
            "global_status": horizon_status,
            "per_year": _metric_rows_by_dimension(value, dimension="target_year", surge_threshold=surge_threshold),
            "per_corridor": (
                [] if incomplete_horizon else _metric_rows_by_dimension(
                    value, dimension="corridor", surge_threshold=surge_threshold
                )
            ),
            "destination_totals": [] if incomplete_horizon else _destination_totals(value),
            "destination_total_aggregate_metrics": {
                key: value for key, value in destination_aggregate.items()
                if str(key).startswith("Destination_Total_")
            },
            "comparable_mass": (
                None if comparable is None else {
                    "destination_year": published_comparable["destination_year"].to_dict(orient="records"),
                    "metrics": published_comparable["metrics"].to_dict(orient="records"),
                    "global_by_year": published_comparable["global_by_year"].to_dict(orient="records"),
                }
            ),
            "world_totals": (
                None if world is None else {
                    "destination_year": published_world["destination_year"].to_dict(orient="records"),
                    "metrics": published_world["metrics"].to_dict(orient="records"),
                }
            ),
            "row_count": int(len(value)),
            "corridor_count": len(stats.clusters),
            "condition_coverage": dict(condition_coverage or {}).get(str(model_id)),
        }
        scientific_tables[str(model_id)] = {
            "bilateral": published_bilateral_metrics.to_dict(orient="records"),
            "bilateral_diagnostics": published_bilateral_diagnostics.to_dict(orient="records"),
            "corridor": published_corridor_metrics.to_dict(orient="records"),
            "destination_total_diagnostics": published_destination_diagnostics.to_dict(orient="records"),
            "sets": {
                name: subset.to_dict(orient="records")
                for name, subset in bilateral["sets"].items()
            } if not incomplete_horizon else {
                name: _retain_year_rows(subset).to_dict(orient="records")
                for name, subset in bilateral["sets"].items()
            },
            "world": None if published_world is None else {
                name: table.to_dict(orient="records")
                for name, table in published_world.items()
            },
            "comparable_mass": None if published_comparable is None else {
                name: table.to_dict(orient="records")
                for name, table in published_comparable.items()
            },
        }

    # 2. Evaluate the predeclared paired flow comparisons.
    pair_jobs = []
    unavailable_pairs: list[dict[str, Any]] = []
    for left_id, right_id in paired_model_pairs:
        if left_id not in ledgers or right_id not in ledgers:
            raise ArtifactError(f"Paired evaluation ledger is missing {left_id} or {right_id}.")
        left_status = _coverage_summary(
            str(left_id), condition_coverage,
            _canonical_frame(ledgers[left_id], context=str(left_id))["target_year"].tolist(),
        )
        right_status = _coverage_summary(
            str(right_id), condition_coverage,
            _canonical_frame(ledgers[right_id], context=str(right_id))["target_year"].tolist(),
        )
        if not left_status["horizon_complete"] or not right_status["horizon_complete"]:
            unavailable_pairs.append({
                "left_model": left_id,
                "right_model": right_id,
                "status": "unavailable_incomplete_horizon",
                "reason": "whole_horizon_paired_comparison_requires_complete_constituents",
                "left_horizon": left_status,
                "right_horizon": right_status,
                "metrics": [],
            })
            continue
        left_frame, right_frame = validate_exact_scored_observation_universe(
            ledgers[left_id], ledgers[right_id],
        )
        left_stats = _sufficient_statistics(left_frame, surge_threshold=surge_threshold)
        right_stats = _sufficient_statistics(right_frame, surge_threshold=surge_threshold)
        # One matrix is captured by this job and reused for every supported
        # metric.  Worker count only changes independent pair scheduling.
        counts = bootstrap_count_matrix(
            len(left_stats.clusters), int(bootstrap_repetitions), int(bootstrap_seed),
        )
        pair_jobs.append(
            lambda left_stats=left_stats, right_stats=right_stats, counts=counts,
            left_id=left_id, right_id=right_id: {
                "left_model": left_id,
                "right_model": right_id,
                "metrics": paired_bootstrap_vectorized(
                    left=left_stats, right=right_stats, count_matrix=counts,
                ),
                "count_matrix_shape": list(counts.shape),
                "bootstrap_seed": int(bootstrap_seed),
                "bootstrap_repetitions": int(bootstrap_repetitions),
                "ordered_corridors": list(left_stats.clusters),
            }
        )
    pair_results = [*unavailable_pairs]
    if pair_jobs:
        pair_results.extend(run_pairwise_statistics(pair_jobs, stats_n_jobs=stats_n_jobs))
    # 3. Publish the compatible metrics through the shared seed/result tables.
    normalized_coverage = dict(condition_coverage or {
        model_id: {"status": "completed", "finite": True}
        for model_id in ledgers
    })
    result = {
        "schema_version": "methodology_v2_evaluation_finalization_v1",
        "per_seed_metrics": per_model,
        "per_year_metrics": {
            model_id: value["per_year"] for model_id, value in per_model.items()
        },
        "global_metrics": {
            model_id: value["global"] for model_id, value in per_model.items()
        },
        "corridor_subsets": {
            model_id: value["per_corridor"] for model_id, value in per_model.items()
        },
        "destination_totals": {
            model_id: value["destination_totals"] for model_id, value in per_model.items()
        },
        "paired_comparisons": pair_results,
        "condition_coverage": normalized_coverage,
        "divergence_inventory": [dict(item) for item in divergence_inventory],
        "metrics": list(BOOTSTRAP_METRICS),
    }
    result["scientific_tables"] = scientific_tables
    metadata = {str(key): dict(value) for key, value in (model_metadata or {}).items()}
    for model_id in scientific_tables:
        if model_id not in metadata:
            raise ArtifactError(
                f"Result metadata is required for {model_id}; category inference from IDs is forbidden."
            )
        if not {"family", "role"} <= set(metadata[model_id]):
            raise ArtifactError(f"Result metadata lacks family/role for {model_id}.")
    seed_aggregate_records = _seed_aggregates(
        per_model,
        normalized_coverage if condition_coverage is not None else None,
        metadata,
        scientific_tables,
    )
    result["seed_aggregates"] = seed_aggregate_records
    seed_metric_frame = pd.DataFrame([
        row for row in seed_aggregate_records if "Metric" in row and "Mean" in row
    ])
    unpaired = build_unpaired_comparisons(seed_metric_frame)
    result["unpaired_comparisons"] = unpaired.to_dict(orient="records")
    result["comparison_outputs"] = {
        "paired_statistical": pair_results,
        "unpaired_descriptive": result["unpaired_comparisons"],
    }
    result["model_metadata"] = metadata
    result["learned_principal_results"] = {
        model_id: tables for model_id, tables in scientific_tables.items()
        if metadata[model_id]["role"] == "principal"
    }
    result["learned_comparison_results"] = {
        model_id: tables for model_id, tables in scientific_tables.items()
        if metadata[model_id]["role"] == "comparison"
    }
    result["controlled_ablation_results"] = {
        model_id: tables for model_id, tables in scientific_tables.items()
        if metadata[model_id]["role"] == "knockout"
    }
    result["deterministic_results"] = {
        model_id: tables for model_id, tables in scientific_tables.items()
        if metadata[model_id]["role"] == "deterministic"
    }
    result["condition_coverage"] = normalized_coverage
    return result
