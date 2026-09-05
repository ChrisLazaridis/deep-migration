#!/usr/bin/env python3
"""
Export human-readable tables and plots from the completed canonical rolling run.

Intended location:
    Run_Management/OECD_Temporal_Migration/scripts/export_final_results.py

This script is deliberately READ-ONLY with respect to the canonical scientific
artifacts.  It reads:

    ROLLING_COMPLETION_AUDIT.json
    ROLLING_FINALIZATION.json

and writes derived reporting artifacts only under:

    <OUTPUT_ROOT>/reporting/

It does NOT:
- train or run inference,
- recompute the canonical evaluation,
- reopen target truth,
- modify rolling/HPO/model/prediction artifacts,
- modify the selection registry.

Historical DGX example only; this is not a default or a public-path requirement:

    cd /nfs1/clazaridis/TemporalLinkPrediction2/Run_Management/OECD_Temporal_Migration
    source ./env.sh
    python3 ./scripts/export_final_results.py

To regenerate an existing reporting directory:

    python3 ./scripts/export_final_results.py --force

It also works on a downloaded local Results directory:

    python export_final_results.py --output-root /path/to/oecd_temporal_migration
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    import numpy as np
    import pandas as pd

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError as exc:  # fail with a useful message
    raise SystemExit(
        "export_final_results.py requires numpy, pandas, and matplotlib. "
        f"Import failed: {exc}"
    ) from exc


AUDIT_FILENAME = "ROLLING_COMPLETION_AUDIT.json"
FINALIZATION_FILENAME = "ROLLING_FINALIZATION.json"
EXPECTED_AUDIT_SCHEMA = "methodology_v2_rolling_completion_audit_v1"
EXPECTED_FINALIZATION_SCHEMA = "methodology_v2_evaluation_finalization_v1"

CORE_GLOBAL_METRICS = (
    "WAPE",
    "CPC",
    "Log_RMSE",
    "Flow_Weighted_Log_MAE",
    "Surge_F1",
    "RMSE",
    "R2",
)
PER_YEAR_PLOT_METRICS = (
    "Log_RMSE",
    "WAPE",
    "CPC",
    "Surge_F1",
)
KNOCKOUT_PLOT_METRICS = (
    "Log_RMSE",
    "WAPE",
    "CPC",
    "Surge_F1",
)
LOWER_IS_BETTER = {
    "MAE",
    "MSE",
    "RMSE",
    "WAPE",
    "Log_MAE",
    "Log_MSE",
    "Log_RMSE",
    "Flow_Weighted_Log_MAE",
    "Destination_Total_MAE",
    "Destination_Total_RMSE",
    "Destination_Total_WAPE",
}
HIGHER_IS_BETTER = {
    "R2",
    "CPC",
    "Surge_Precision",
    "Surge_Recall",
    "Surge_F1",
    "Decline_Precision",
    "Decline_Recall",
    "Decline_F1",
    "Direction_Accuracy",
    "Spearman_Rho",
}

FORBIDDEN_CANONICAL_TOP_LEVEL_WRITES = {
    "models",
    "predictions",
    "prediction_only",
    "cohorts",
    "canonical_hpo",
    "selection_registry.json",
    AUDIT_FILENAME,
    FINALIZATION_FILENAME,
}


class ReportError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export CSV tables and PNG plots from a completed canonical "
            "ROLLING_FINALIZATION.json without modifying scientific artifacts."
        )
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help=(
            "Canonical oecd_temporal_migration Results directory. "
            "Defaults to $OUTPUT_ROOT."
        ),
    )
    parser.add_argument(
        "--report-dir-name",
        default="reporting",
        help=(
            "Single directory name created below OUTPUT_ROOT "
            "(default: reporting)."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing derived reporting directory.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=180,
        help="PNG resolution (default: 180).",
    )
    parser.add_argument(
        "--top-k-summary",
        type=int,
        default=5,
        help="Number of ranked models shown per core metric in README (default: 5).",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json_object(path: Path, *, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise ReportError(f"{label} is missing: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReportError(f"{label} is unreadable/malformed: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ReportError(f"{label} must contain a JSON object: {path}")
    return value


def safe_component(value: str, *, label: str) -> str:
    raw = str(value)
    if (
        not raw
        or raw in {".", ".."}
        or Path(raw).name != raw
        or "/" in raw
        or "\\" in raw
    ):
        raise ReportError(f"{label} must be one safe directory-name component.")
    return raw


def safe_slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._")
    return slug or "value"


def json_scalar(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
        return None if not math.isfinite(value) else value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, default=json_scalar)
        + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n")


def flatten_mapping_records(
    mapping: Mapping[str, Any],
    *,
    identity_column: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for identity, value in mapping.items():
        if isinstance(value, Mapping):
            row: dict[str, Any] = {identity_column: str(identity)}
            for key, item in value.items():
                if isinstance(item, (Mapping, list, tuple)):
                    row[str(key)] = json.dumps(item, sort_keys=True, default=json_scalar)
                else:
                    row[str(key)] = item
            rows.append(row)
        else:
            rows.append({identity_column: str(identity), "Value": value})
    return pd.DataFrame(rows)


def records_frame(value: Any) -> pd.DataFrame:
    if not isinstance(value, list):
        return pd.DataFrame()
    rows = [dict(row) for row in value if isinstance(row, Mapping)]
    return pd.DataFrame(rows)


def add_model_label(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    if result.empty:
        result["Model_Label"] = pd.Series(dtype="object")
        return result

    family = (
        result["Model_Family"].astype(str)
        if "Model_Family" in result
        else pd.Series("", index=result.index)
    )
    condition = (
        result["Condition"].astype(str)
        if "Condition" in result
        else pd.Series("default", index=result.index)
    )
    labels = []
    for fam, cond in zip(family, condition):
        if cond in {"", "None", "none", "null", "default", "nan"}:
            labels.append(fam)
        else:
            labels.append(f"{fam}/{cond}")
    result["Model_Label"] = labels
    return result


def normalize_year_column(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    if "Year" not in result:
        return result

    def convert(value: Any) -> Any:
        if value is None:
            return value
        text = str(value)
        if text.lower() in {"all", "nan", "none"}:
            return "All"
        try:
            numeric = float(value)
            if numeric.is_integer():
                return int(numeric)
        except (TypeError, ValueError):
            pass
        return value

    result["Year"] = result["Year"].map(convert)
    return result


def metric_rows(seed_aggregates: pd.DataFrame) -> pd.DataFrame:
    if seed_aggregates.empty or "Metric" not in seed_aggregates:
        return pd.DataFrame()
    result = seed_aggregates.loc[seed_aggregates["Metric"].notna()].copy()
    result = normalize_year_column(result)
    result = add_model_label(result)
    return result


def coverage_rows(seed_aggregates: pd.DataFrame) -> pd.DataFrame:
    if seed_aggregates.empty:
        return pd.DataFrame()
    if "Metric" not in seed_aggregates:
        return seed_aggregates.copy()
    return seed_aggregates.loc[seed_aggregates["Metric"].isna()].copy()


def filter_global_bilateral(
    frame: pd.DataFrame,
    *,
    primary_only: bool = False,
) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    mask = pd.Series(True, index=frame.index)

    if "Metric_Domain" in frame:
        mask &= frame["Metric_Domain"].astype(str).eq("bilateral")
    if "Eval_Set" in frame:
        mask &= frame["Eval_Set"].astype(str).eq("Global")
    if "Aggregation" in frame:
        mask &= frame["Aggregation"].astype(str).eq("All")
    if "Year" in frame:
        mask &= frame["Year"].astype(str).eq("All")
    if "Status" in frame:
        mask &= frame["Status"].astype(str).eq("complete")
    if primary_only and "Primary_Result" in frame:
        mask &= frame["Primary_Result"].fillna(False).astype(bool)
    return frame.loc[mask].copy()


def flatten_paired_comparisons(value: Any) -> pd.DataFrame:
    if not isinstance(value, list):
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for pair in value:
        if not isinstance(pair, Mapping):
            continue
        left = str(pair.get("left_model", pair.get("Left_Model_Identity", "")))
        right = str(pair.get("right_model", pair.get("Right_Model_Identity", "")))
        status = str(pair.get("status", "available"))
        metrics = pair.get("metrics")

        if isinstance(metrics, Mapping):
            for metric, payload in metrics.items():
                if not isinstance(payload, Mapping):
                    continue
                rows.append(
                    {
                        "Left_Model_Identity": left,
                        "Right_Model_Identity": right,
                        "Pairing_Basis": infer_pairing_basis(left, right),
                        "Status": status,
                        "Metric": str(metric),
                        "Point_Delta_Left_Minus_Right": payload.get("point"),
                        "Bootstrap_SE": payload.get("standard_error"),
                        "Bootstrap_CI_Lower": payload.get("ci_lower"),
                        "Bootstrap_CI_Upper": payload.get("ci_upper"),
                        "Bootstrap_Replicate_Count": (
                            len(payload.get("replicates", []))
                            if isinstance(payload.get("replicates"), list)
                            else None
                        ),
                    }
                )
        elif isinstance(metrics, list):
            # Explicitly unavailable comparisons in canonical finalization.
            if not metrics:
                rows.append(
                    {
                        "Left_Model_Identity": left,
                        "Right_Model_Identity": right,
                        "Pairing_Basis": infer_pairing_basis(left, right),
                        "Status": status,
                        "Metric": None,
                        "Reason": pair.get("reason"),
                    }
                )
        else:
            rows.append(
                {
                    "Left_Model_Identity": left,
                    "Right_Model_Identity": right,
                    "Pairing_Basis": infer_pairing_basis(left, right),
                    "Status": status,
                    "Metric": None,
                    "Reason": pair.get("reason"),
                }
            )
    return pd.DataFrame(rows)


def infer_pairing_basis(left: str, right: str) -> str:
    if (
        left.startswith("fusion:rolling:")
        and right.startswith("fusion:rf_distill:")
    ):
        return "plan2_shared_fusion_initialization"
    if left.startswith("fusion:") and "knockout_" in right:
        return "parent_vs_single_representation_knockout"
    return "canonical_paired_comparison"


def extract_seed(identity: str) -> int | None:
    match = re.search(r":seed(\d+)$", str(identity))
    return int(match.group(1)) if match else None


def pivot_global_metrics(global_frame: pd.DataFrame) -> pd.DataFrame:
    if global_frame.empty:
        return pd.DataFrame()
    keys = [
        column
        for column in (
            "Model_Label",
            "Model_Family",
            "Condition",
            "Role",
            "Model_Group",
            "Seed_Invariant",
            "Primary_Result",
            "Status",
        )
        if column in global_frame
    ]
    if not keys or not {"Metric", "Mean"} <= set(global_frame):
        return pd.DataFrame()
    mean = global_frame.pivot_table(
        index=keys,
        columns="Metric",
        values="Mean",
        aggfunc="first",
        dropna=False,
    )
    mean.columns = [f"{column}_Mean" for column in mean.columns]
    if "Sample_SD" in global_frame:
        sd = global_frame.pivot_table(
            index=keys,
            columns="Metric",
            values="Sample_SD",
            aggfunc="first",
            dropna=False,
        )
        sd.columns = [f"{column}_Sample_SD" for column in sd.columns]
        wide = mean.join(sd, how="outer")
    else:
        wide = mean
    return wide.reset_index()


def flatten_scientific_tables(finalization: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    scientific = finalization.get("scientific_tables")
    if not isinstance(scientific, Mapping):
        return {}

    buckets: dict[str, list[pd.DataFrame]] = {}

    def append(
        name: str,
        model_id: str,
        rows: Any,
        *,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        frame = records_frame(rows)
        if frame.empty:
            return
        frame.insert(0, "Model_Identity", str(model_id))
        if extra:
            for key, value in reversed(list(extra.items())):
                frame.insert(1, str(key), value)
        buckets.setdefault(name, []).append(frame)

    for model_id, tables in scientific.items():
        if not isinstance(tables, Mapping):
            continue
        append("scientific_bilateral_metrics.csv", model_id, tables.get("bilateral"))
        append(
            "scientific_bilateral_diagnostics.csv",
            model_id,
            tables.get("bilateral_diagnostics"),
        )
        append("scientific_corridor_metrics.csv", model_id, tables.get("corridor"))
        append(
            "scientific_destination_total_diagnostics.csv",
            model_id,
            tables.get("destination_total_diagnostics"),
        )

        sets = tables.get("sets")
        if isinstance(sets, Mapping):
            for set_name, rows in sets.items():
                append(
                    "scientific_bilateral_sets.csv",
                    model_id,
                    rows,
                    extra={"Set_Name": str(set_name)},
                )

        world = tables.get("world")
        if isinstance(world, Mapping):
            for table_name, rows in world.items():
                append(
                    "scientific_world_tables.csv",
                    model_id,
                    rows,
                    extra={"World_Table": str(table_name)},
                )

        comparable = tables.get("comparable_mass")
        if isinstance(comparable, Mapping):
            for table_name, rows in comparable.items():
                append(
                    "scientific_comparable_mass_tables.csv",
                    model_id,
                    rows,
                    extra={"Comparable_Table": str(table_name)},
                )

    return {
        filename: pd.concat(frames, ignore_index=True, sort=False)
        for filename, frames in buckets.items()
        if frames
    }


def save_figure(path: Path, figure: plt.Figure, *, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def plot_global_metric(
    global_primary: pd.DataFrame,
    metric: str,
    *,
    plots_root: Path,
    dpi: int,
) -> Path | None:
    if global_primary.empty or "Metric" not in global_primary:
        return None
    frame = global_primary.loc[
        global_primary["Metric"].astype(str).eq(metric)
        & global_primary["Mean"].notna()
    ].copy()
    if frame.empty:
        return None

    ascending = metric in LOWER_IS_BETTER
    frame = frame.sort_values(["Mean", "Model_Label"], ascending=[ascending, True])
    means = frame["Mean"].astype(float).to_numpy()
    labels = frame["Model_Label"].astype(str).tolist()
    errors = (
        frame["Sample_SD"].fillna(0.0).astype(float).to_numpy()
        if "Sample_SD" in frame
        else None
    )

    height = max(4.8, 0.38 * len(frame) + 1.5)
    figure, axis = plt.subplots(figsize=(10.0, height))
    positions = np.arange(len(frame))
    axis.barh(positions, means, xerr=errors, capsize=2)
    axis.set_yticks(positions)
    axis.set_yticklabels(labels)
    axis.invert_yaxis()
    axis.set_xlabel(metric)
    direction = (
        "lower is better"
        if metric in LOWER_IS_BETTER
        else "higher is better"
        if metric in HIGHER_IS_BETTER
        else "model comparison"
    )
    axis.set_title(f"Global bilateral {metric} ({direction})")
    axis.grid(axis="x", alpha=0.25)

    path = plots_root / f"global_{safe_slug(metric)}.png"
    save_figure(path, figure, dpi=dpi)
    return path


def plot_per_year_metric(
    metrics: pd.DataFrame,
    metric: str,
    *,
    plots_root: Path,
    dpi: int,
) -> Path | None:
    if metrics.empty:
        return None
    required = {"Metric", "Mean", "Year", "Model_Label"}
    if not required <= set(metrics):
        return None

    mask = metrics["Metric"].astype(str).eq(metric)
    if "Metric_Domain" in metrics:
        mask &= metrics["Metric_Domain"].astype(str).eq("bilateral")
    if "Eval_Set" in metrics:
        mask &= metrics["Eval_Set"].astype(str).eq("Global")
    if "Aggregation" in metrics:
        mask &= metrics["Aggregation"].astype(str).eq("Year")
    if "Primary_Result" in metrics:
        mask &= metrics["Primary_Result"].fillna(False).astype(bool)
    if "Model_Group" in metrics:
        mask &= metrics["Model_Group"].astype(str).isin(
            {"learned_principal_model", "learned_comparison_model"}
        )
    if "Status" in metrics:
        mask &= metrics["Status"].astype(str).eq("complete")

    frame = metrics.loc[mask & metrics["Mean"].notna()].copy()
    if frame.empty:
        return None

    frame["Year_Numeric"] = pd.to_numeric(frame["Year"], errors="coerce")
    frame = frame.loc[frame["Year_Numeric"].notna()].copy()
    if frame.empty:
        return None

    figure, axis = plt.subplots(figsize=(10.5, 6.2))
    for label, group in frame.groupby("Model_Label", sort=True):
        ordered = group.sort_values("Year_Numeric")
        axis.plot(
            ordered["Year_Numeric"].astype(int),
            ordered["Mean"].astype(float),
            marker="o",
            label=str(label),
        )
    axis.set_xlabel("Target year")
    axis.set_ylabel(metric)
    axis.set_title(f"Per-year global bilateral {metric}")
    axis.grid(alpha=0.25)
    axis.legend(fontsize="small", ncol=2)

    path = plots_root / f"per_year_{safe_slug(metric)}.png"
    save_figure(path, figure, dpi=dpi)
    return path


def plot_fusion_condition_deltas(
    paired: pd.DataFrame,
    *,
    plots_root: Path,
    dpi: int,
) -> Path | None:
    if paired.empty or "Pairing_Basis" not in paired:
        return None
    frame = paired.loc[
        paired["Pairing_Basis"].astype(str).eq("plan2_shared_fusion_initialization")
        & paired["Metric"].isin(KNOCKOUT_PLOT_METRICS)
        & paired["Point_Delta_Left_Minus_Right"].notna()
    ].copy()
    if frame.empty:
        return None

    grouped = (
        frame.groupby("Metric", sort=False)["Point_Delta_Left_Minus_Right"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    metric_order = [m for m in KNOCKOUT_PLOT_METRICS if m in set(grouped["Metric"])]
    grouped["Metric"] = pd.Categorical(grouped["Metric"], metric_order, ordered=True)
    grouped = grouped.sort_values("Metric")

    figure, axis = plt.subplots(figsize=(8.5, 5.2))
    x = np.arange(len(grouped))
    axis.bar(
        x,
        grouped["mean"].astype(float),
        yerr=grouped["std"].fillna(0.0).astype(float),
        capsize=3,
    )
    axis.axhline(0.0, linewidth=0.8)
    axis.set_xticks(x)
    axis.set_xticklabels(grouped["Metric"].astype(str), rotation=25, ha="right")
    axis.set_ylabel("Rolling minus RF-distill")
    axis.set_title("Fusion paired point deltas across seeds (mean ± sample SD)")
    axis.grid(axis="y", alpha=0.25)

    path = plots_root / "fusion_rolling_minus_rf_distill.png"
    save_figure(path, figure, dpi=dpi)
    return path


def knockout_identity_label(identity: str) -> str:
    text = str(identity)
    parts = text.split(":")
    condition = parts[1] if len(parts) > 1 else text
    condition = re.sub(r"_knockout_", " -", condition)
    return condition


def plot_knockout_delta(
    paired: pd.DataFrame,
    metric: str,
    *,
    plots_root: Path,
    dpi: int,
) -> Path | None:
    if paired.empty:
        return None
    frame = paired.loc[
        paired["Pairing_Basis"].astype(str).eq(
            "parent_vs_single_representation_knockout"
        )
        & paired["Metric"].astype(str).eq(metric)
        & paired["Point_Delta_Left_Minus_Right"].notna()
    ].copy()
    if frame.empty:
        return None

    frame["Comparison"] = frame["Right_Model_Identity"].map(knockout_identity_label)
    grouped = (
        frame.groupby("Comparison", sort=True)["Point_Delta_Left_Minus_Right"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )

    figure, axis = plt.subplots(figsize=(9.5, 5.4))
    positions = np.arange(len(grouped))
    axis.bar(
        positions,
        grouped["mean"].astype(float),
        yerr=grouped["std"].fillna(0.0).astype(float),
        capsize=3,
    )
    axis.axhline(0.0, linewidth=0.8)
    axis.set_xticks(positions)
    axis.set_xticklabels(grouped["Comparison"].astype(str), rotation=40, ha="right")
    axis.set_ylabel("Parent minus knockout")
    axis.set_title(f"Representation knockout delta: {metric}")
    axis.grid(axis="y", alpha=0.25)

    path = plots_root / f"knockout_delta_{safe_slug(metric)}.png"
    save_figure(path, figure, dpi=dpi)
    return path


def format_value(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "NA"
    if abs(number) >= 1000:
        return f"{number:,.3f}"
    return f"{number:.6f}"


def rank_metric(frame: pd.DataFrame, metric: str, top_k: int) -> pd.DataFrame:
    selected = frame.loc[
        frame["Metric"].astype(str).eq(metric) & frame["Mean"].notna()
    ].copy()
    if selected.empty:
        return selected
    ascending = metric in LOWER_IS_BETTER
    return selected.sort_values(
        ["Mean", "Model_Label"],
        ascending=[ascending, True],
    ).head(max(1, int(top_k)))


def build_readme(
    *,
    audit: Mapping[str, Any],
    finalization: Mapping[str, Any],
    global_primary: pd.DataFrame,
    paired: pd.DataFrame,
    generated_files: Sequence[Path],
    output_root: Path,
    report_root: Path,
    top_k: int,
) -> str:
    lines: list[str] = [
        "# Canonical rolling final report",
        "",
        "This directory is a **derived, read-only reporting layer**.",
        "The canonical scientific artifacts remain in the parent Results directory.",
        "",
        "## Integrity",
        "",
        f"- Audit schema: `{audit.get('schema_version')}`",
        f"- Audit complete: `{audit.get('complete')}`",
        f"- Planned units: `{audit.get('planned_unit_count')}`",
        f"- Terminal units: `{audit.get('terminal_unit_count')}`",
        f"- Incomplete units: `{len(audit.get('incomplete_units', []))}`",
        f"- Finalization schema: `{finalization.get('schema_version')}`",
        f"- Divergence records: `{len(finalization.get('divergence_inventory', []))}`",
        "",
        "## Primary global bilateral rankings",
        "",
        "Rankings below use the canonical five-seed aggregate where applicable and "
        "the deterministic estimate for seed-invariant rules.",
        "",
    ]

    for metric in CORE_GLOBAL_METRICS:
        ranked = rank_metric(global_primary, metric, top_k)
        if ranked.empty:
            continue
        direction = (
            "lower is better"
            if metric in LOWER_IS_BETTER
            else "higher is better"
            if metric in HIGHER_IS_BETTER
            else "ranking"
        )
        lines.extend([f"### {metric} ({direction})", ""])
        for rank, (_, row) in enumerate(ranked.iterrows(), start=1):
            sd = row.get("Sample_SD")
            sd_text = ""
            if sd is not None and pd.notna(sd):
                sd_text = f" ± {format_value(sd)}"
            lines.append(
                f"{rank}. **{row['Model_Label']}** — "
                f"{format_value(row['Mean'])}{sd_text}"
            )
        lines.append("")

    fusion = global_primary.loc[
        global_primary.get("Model_Family", pd.Series("", index=global_primary.index))
        .astype(str)
        .eq("fusion")
        & global_primary.get("Condition", pd.Series("", index=global_primary.index))
        .astype(str)
        .isin({"rolling", "rf_distill"})
        & global_primary["Metric"].isin(CORE_GLOBAL_METRICS)
    ].copy()
    if not fusion.empty:
        lines.extend(["## Fusion parent metrics", ""])
        pivot = fusion.pivot_table(
            index="Metric",
            columns="Condition",
            values="Mean",
            aggfunc="first",
        )
        lines.append("| Metric | Rolling | RF-distill |")
        lines.append("|---|---:|---:|")
        for metric in CORE_GLOBAL_METRICS:
            if metric not in pivot.index:
                continue
            rolling = pivot.loc[metric].get("rolling")
            distill = pivot.loc[metric].get("rf_distill")
            lines.append(
                f"| {metric} | {format_value(rolling)} | {format_value(distill)} |"
            )
        lines.append("")

    if not paired.empty:
        fusion_pair = paired.loc[
            paired["Pairing_Basis"].astype(str).eq(
                "plan2_shared_fusion_initialization"
            )
            & paired["Metric"].isin(CORE_GLOBAL_METRICS)
            & paired["Point_Delta_Left_Minus_Right"].notna()
        ]
        if not fusion_pair.empty:
            lines.extend(
                [
                    "## Paired Fusion rolling − RF-distill deltas",
                    "",
                    "These are summaries of the canonical per-seed paired point deltas. "
                    "The CSV retains each seed's canonical corridor-bootstrap SE/CI.",
                    "",
                    "| Metric | Mean delta across seeds | Sample SD | N |",
                    "|---|---:|---:|---:|",
                ]
            )
            grouped = (
                fusion_pair.groupby("Metric")["Point_Delta_Left_Minus_Right"]
                .agg(["mean", "std", "count"])
            )
            for metric in CORE_GLOBAL_METRICS:
                if metric not in grouped.index:
                    continue
                row = grouped.loc[metric]
                lines.append(
                    f"| {metric} | {format_value(row['mean'])} | "
                    f"{format_value(row['std'])} | {int(row['count'])} |"
                )
            lines.append("")

    lines.extend(
        [
            "## Files",
            "",
            f"- Source audit: `{(output_root / AUDIT_FILENAME).name}`",
            f"- Source finalization: `{(output_root / FINALIZATION_FILENAME).name}`",
            "- `tables/` contains flattened canonical CSVs.",
            "- `plots/` contains derived PNG figures.",
            "- `REPORT_MANIFEST.json` records SHA-256 hashes for all generated outputs.",
            "",
            "Generated files:",
            "",
        ]
    )
    for path in sorted(generated_files):
        try:
            rel = path.relative_to(report_root)
        except ValueError:
            continue
        lines.append(f"- `{rel.as_posix()}`")
    lines.append("")
    return "\n".join(lines)


def make_tables(
    *,
    finalization: Mapping[str, Any],
    tables_root: Path,
) -> tuple[list[Path], dict[str, pd.DataFrame]]:
    generated: list[Path] = []

    seed_all = records_frame(finalization.get("seed_aggregates", []))
    metrics = metric_rows(seed_all)
    coverage = coverage_rows(seed_all)
    global_all = filter_global_bilateral(metrics, primary_only=False)
    global_primary = filter_global_bilateral(metrics, primary_only=True)
    paired = flatten_paired_comparisons(finalization.get("paired_comparisons", []))
    unpaired = records_frame(finalization.get("unpaired_comparisons", []))

    tables: dict[str, pd.DataFrame] = {
        "seed_aggregates_all.csv": seed_all,
        "seed_coverage.csv": coverage,
        "global_metrics_all_models_long.csv": global_all,
        "global_primary_metrics_long.csv": global_primary,
        "global_primary_metrics_wide.csv": pivot_global_metrics(global_primary),
        "per_year_metrics.csv": metrics.loc[
            (
                metrics.get("Metric_Domain", pd.Series("", index=metrics.index))
                .astype(str)
                .eq("bilateral")
            )
            & (
                metrics.get("Eval_Set", pd.Series("", index=metrics.index))
                .astype(str)
                .eq("Global")
            )
            & (
                metrics.get("Aggregation", pd.Series("", index=metrics.index))
                .astype(str)
                .eq("Year")
            )
        ].copy(),
        "surge_metrics.csv": metrics.loc[
            metrics.get("Metric", pd.Series("", index=metrics.index))
            .astype(str)
            .str.startswith("Surge_")
        ].copy(),
        "decline_metrics.csv": metrics.loc[
            metrics.get("Metric", pd.Series("", index=metrics.index))
            .astype(str)
            .str.startswith("Decline_")
        ].copy(),
        "comparable_mass_metrics.csv": metrics.loc[
            metrics.get("Metric_Domain", pd.Series("", index=metrics.index))
            .astype(str)
            .eq("comparable_mass")
        ].copy(),
        "learned_principal_models.csv": global_primary.loc[
            global_primary.get("Model_Group", pd.Series("", index=global_primary.index))
            .astype(str)
            .eq("learned_principal_model")
        ].copy(),
        "learned_comparison_models.csv": global_primary.loc[
            global_primary.get("Model_Group", pd.Series("", index=global_primary.index))
            .astype(str)
            .eq("learned_comparison_model")
        ].copy(),
        "controlled_ablation_results.csv": global_all.loc[
            global_all.get("Model_Group", pd.Series("", index=global_all.index))
            .astype(str)
            .eq("controlled_ablation")
        ].copy(),
        "deterministic_naive_baselines.csv": global_all.loc[
            global_all.get("Model_Group", pd.Series("", index=global_all.index))
            .astype(str)
            .eq("deterministic_naive_baseline")
        ].copy(),
        "paired_comparisons_summary.csv": paired,
        "unpaired_comparisons.csv": unpaired,
        "condition_coverage.csv": flatten_mapping_records(
            finalization.get("condition_coverage", {})
            if isinstance(finalization.get("condition_coverage"), Mapping)
            else {},
            identity_column="Model_Identity",
        ),
        "model_metadata.csv": flatten_mapping_records(
            finalization.get("model_metadata", {})
            if isinstance(finalization.get("model_metadata"), Mapping)
            else {},
            identity_column="Model_Identity",
        ),
        "model_year_inventory.csv": records_frame(
            finalization.get("model_year_inventory", [])
        ),
        "divergence_inventory.csv": records_frame(
            finalization.get("divergence_inventory", [])
        ),
        "unpaired_comparisons_raw.csv": unpaired,
    }

    secondary = finalization.get("secondary_ensembles")
    secondary_rows = []
    if isinstance(secondary, Mapping):
        for identity, payload in secondary.items():
            if isinstance(payload, Mapping):
                secondary_rows.append(
                    {
                        "Ensemble_Identity": str(identity),
                        **{
                            str(k): (
                                json.dumps(v, sort_keys=True, default=json_scalar)
                                if isinstance(v, (Mapping, list, tuple))
                                else v
                            )
                            for k, v in payload.items()
                        },
                    }
                )
    tables["secondary_ensembles_inventory.csv"] = pd.DataFrame(secondary_rows)

    pair_inventory = finalization.get("paired_comparison_inventory")
    if isinstance(pair_inventory, Mapping):
        tables["paired_comparison_inventory.csv"] = records_frame(
            pair_inventory.get("pairs", [])
        )

    # Canonical per-model global values (per seed / deterministic / ensemble).
    global_metrics = finalization.get("global_metrics")
    global_rows = []
    if isinstance(global_metrics, Mapping):
        metadata = finalization.get("model_metadata")
        metadata = metadata if isinstance(metadata, Mapping) else {}
        for model_id, values in global_metrics.items():
            if values is None or not isinstance(values, Mapping):
                continue
            row = {"Model_Identity": str(model_id)}
            if isinstance(metadata.get(model_id), Mapping):
                for key in ("family", "condition", "role", "model_group", "seed"):
                    row[key] = metadata[model_id].get(key)
            row.update(dict(values))
            global_rows.append(row)
    tables["canonical_global_metrics_by_model_identity.csv"] = pd.DataFrame(global_rows)

    # Flatten the complete canonical scientific tables. These may be large.
    tables.update(flatten_scientific_tables(finalization))

    for filename, frame in tables.items():
        path = tables_root / filename
        write_csv(path, frame)
        generated.append(path)

    context = {
        "seed_all": seed_all,
        "metrics": metrics,
        "global_all": global_all,
        "global_primary": global_primary,
        "paired": paired,
        "unpaired": unpaired,
    }
    return generated, context


def make_plots(
    *,
    context: Mapping[str, pd.DataFrame],
    plots_root: Path,
    dpi: int,
) -> list[Path]:
    generated: list[Path] = []
    global_primary = context["global_primary"]
    metrics = context["metrics"]
    paired = context["paired"]

    for metric in CORE_GLOBAL_METRICS:
        path = plot_global_metric(
            global_primary,
            metric,
            plots_root=plots_root,
            dpi=dpi,
        )
        if path is not None:
            generated.append(path)

    for metric in PER_YEAR_PLOT_METRICS:
        path = plot_per_year_metric(
            metrics,
            metric,
            plots_root=plots_root,
            dpi=dpi,
        )
        if path is not None:
            generated.append(path)

    path = plot_fusion_condition_deltas(
        paired,
        plots_root=plots_root,
        dpi=dpi,
    )
    if path is not None:
        generated.append(path)

    for metric in KNOCKOUT_PLOT_METRICS:
        path = plot_knockout_delta(
            paired,
            metric,
            plots_root=plots_root,
            dpi=dpi,
        )
        if path is not None:
            generated.append(path)

    return generated


def validate_sources(
    *,
    audit: Mapping[str, Any],
    finalization: Mapping[str, Any],
) -> None:
    if audit.get("schema_version") != EXPECTED_AUDIT_SCHEMA:
        raise ReportError(
            "Unexpected rolling-audit schema: "
            f"{audit.get('schema_version')!r}; expected {EXPECTED_AUDIT_SCHEMA!r}."
        )
    if audit.get("complete") is not True:
        raise ReportError(
            "Rolling completion audit is not complete. Refusing to generate a final report."
        )
    planned = audit.get("planned_unit_count")
    terminal = audit.get("terminal_unit_count")
    if planned is None or terminal is None or int(planned) != int(terminal):
        raise ReportError(
            f"Rolling audit does not have full terminal coverage: "
            f"planned={planned}, terminal={terminal}."
        )
    incomplete = audit.get("incomplete_units")
    if incomplete:
        raise ReportError(
            f"Rolling audit contains incomplete units: {incomplete!r}."
        )

    if finalization.get("schema_version") != EXPECTED_FINALIZATION_SCHEMA:
        raise ReportError(
            "Unexpected rolling-finalization schema: "
            f"{finalization.get('schema_version')!r}; "
            f"expected {EXPECTED_FINALIZATION_SCHEMA!r}."
        )
    required = {
        "global_metrics",
        "per_year_metrics",
        "paired_comparisons",
        "scientific_tables",
        "seed_aggregates",
        "model_metadata",
        "condition_coverage",
        "rolling_audit",
    }
    missing = sorted(required - set(finalization))
    if missing:
        raise ReportError(
            f"ROLLING_FINALIZATION.json is missing required keys: {missing}."
        )
    embedded_audit = finalization.get("rolling_audit")
    if not isinstance(embedded_audit, Mapping) or embedded_audit.get("complete") is not True:
        raise ReportError(
            "Finalization does not embed a complete rolling audit."
        )
    if int(embedded_audit.get("planned_unit_count", -1)) != int(planned):
        raise ReportError(
            "Standalone and embedded rolling audits disagree on planned-unit count."
        )


def manifest_for(
    *,
    output_root: Path,
    report_root: Path,
    source_paths: Sequence[Path],
    generated_paths: Sequence[Path],
) -> dict[str, Any]:
    def record(path: Path, base: Path) -> dict[str, Any]:
        return {
            "path": path.relative_to(base).as_posix(),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }

    return {
        "schema_version": "canonical_rolling_derived_reporting_v1",
        "read_only_scientific_sources": [
            record(path, output_root) for path in source_paths
        ],
        "generated_artifacts": [
            record(path, report_root)
            for path in sorted(generated_paths)
            if path.is_file()
        ],
        "scientific_artifacts_modified": False,
        "metrics_recomputed": False,
        "bootstrap_recomputed": False,
        "model_training_or_inference_run": False,
    }


def main() -> int:
    args = parse_args()

    output_root = args.output_root
    if output_root is None:
        env_value = os.environ.get("OUTPUT_ROOT")
        if not env_value:
            raise ReportError(
                "OUTPUT_ROOT is not set. Source Run_Management/env.sh or pass "
                "--output-root /path/to/oecd_temporal_migration."
            )
        output_root = Path(env_value)
    output_root = output_root.expanduser().resolve()
    if not output_root.is_dir():
        raise ReportError(f"OUTPUT_ROOT is not a directory: {output_root}")

    report_name = safe_component(args.report_dir_name, label="--report-dir-name")
    if report_name in FORBIDDEN_CANONICAL_TOP_LEVEL_WRITES:
        raise ReportError(
            f"Refusing to use canonical artifact name as report directory: {report_name}"
        )
    report_root = (output_root / report_name).resolve()
    try:
        report_root.relative_to(output_root)
    except ValueError as exc:
        raise ReportError("Reporting directory escapes OUTPUT_ROOT.") from exc
    if report_root == output_root:
        raise ReportError("Reporting directory may not equal OUTPUT_ROOT.")

    audit_path = output_root / AUDIT_FILENAME
    finalization_path = output_root / FINALIZATION_FILENAME
    audit = read_json_object(audit_path, label="rolling completion audit")
    finalization = read_json_object(
        finalization_path,
        label="rolling finalization",
    )
    validate_sources(audit=audit, finalization=finalization)

    if report_root.exists():
        if not args.force:
            if any(report_root.iterdir()):
                raise ReportError(
                    f"Derived reporting directory already exists and is non-empty: "
                    f"{report_root}. Use --force to regenerate it."
                )
        else:
            shutil.rmtree(report_root)

    tables_root = report_root / "tables"
    plots_root = report_root / "plots"
    tables_root.mkdir(parents=True, exist_ok=True)
    plots_root.mkdir(parents=True, exist_ok=True)

    table_paths, context = make_tables(
        finalization=finalization,
        tables_root=tables_root,
    )
    plot_paths = make_plots(
        context=context,
        plots_root=plots_root,
        dpi=max(72, int(args.dpi)),
    )

    generated: list[Path] = [*table_paths, *plot_paths]

    readme_path = report_root / "README.md"
    readme_path.write_text(
        build_readme(
            audit=audit,
            finalization=finalization,
            global_primary=context["global_primary"],
            paired=context["paired"],
            generated_files=generated,
            output_root=output_root,
            report_root=report_root,
            top_k=max(1, int(args.top_k_summary)),
        ),
        encoding="utf-8",
    )
    generated.append(readme_path)

    manifest_path = report_root / "REPORT_MANIFEST.json"
    write_json(
        manifest_path,
        manifest_for(
            output_root=output_root,
            report_root=report_root,
            source_paths=[audit_path, finalization_path],
            generated_paths=generated,
        ),
    )

    print("Canonical rolling reporting export complete.")
    print(f"  Source audit:        {audit_path}")
    print(f"  Source finalization: {finalization_path}")
    print(f"  Reporting root:      {report_root}")
    print(f"  CSV tables:          {len(table_paths)}")
    print(f"  PNG plots:           {len(plot_paths)}")
    print(f"  Manifest:            {manifest_path}")
    print("")
    print("Scientific artifacts modified: NO")
    print("Metrics recomputed: NO")
    print("Bootstrap recomputed: NO")
    print("Training/inference run: NO")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ReportError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
