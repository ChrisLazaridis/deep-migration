"""Machine-generated stable Plan-3 result tables."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from Scientific_Protocol.artifacts import atomic_write_bytes, sha256_file

from .paths import EvaluationRunLayout


def _write_csv(path: Path, frame: pd.DataFrame) -> str:
    data = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return atomic_write_bytes(path, data)


def _write_figure(path: Path, figure: plt.Figure) -> str:
    buffer = BytesIO()
    figure.savefig(
        buffer,
        format="png",
        dpi=160,
        bbox_inches="tight",
        metadata={"Software": "TemporalLinkPrediction2 Plan-3"},
    )
    plt.close(figure)
    return atomic_write_bytes(path, buffer.getvalue())


def _model_group(frame: pd.DataFrame) -> pd.Series:
    return (
        frame["Model_Family"].astype(str)
        + ":"
        + frame["Condition"].astype(str)
    )


def generate_tables(
    *,
    layout: EvaluationRunLayout,
    seed_summary: pd.DataFrame,
    per_seed_metrics: pd.DataFrame,
    comparable_metrics: pd.DataFrame,
    paired: pd.DataFrame,
    unpaired: pd.DataFrame,
    inventory: pd.DataFrame,
    ensemble_metrics: pd.DataFrame | None = None,
    destination_total_diagnostics: pd.DataFrame | None = None,
    condition_coverage: pd.DataFrame | None = None,
) -> dict[str, Mapping[str, str | int]]:
    """Derive every human-facing CSV from machine-readable artifacts."""
    global_primary = seed_summary.loc[
        (seed_summary.get("Metric_Domain") == "bilateral")
        & (seed_summary.get("Eval_Set") == "Global")
        & (seed_summary.get("Aggregation") == "All")
        & (seed_summary.get("Year").astype(str) == "All")
    ].copy()
    primary_mask = (
        global_primary["Primary_Result"].astype(bool)
        if "Primary_Result" in global_primary
        else pd.Series(True, index=global_primary.index)
    )
    model_group = (
        global_primary["Model_Group"]
        if "Model_Group" in global_primary
        else pd.Series("learned_comparison_model", index=global_primary.index)
    )
    primary = global_primary.loc[primary_mask].copy()
    learned_principal = primary.loc[
        primary.get("Model_Group", model_group.loc[primary.index]) == "learned_principal_model"
    ].copy()
    learned_comparison = primary.loc[
        primary.get("Model_Group", model_group.loc[primary.index]) == "learned_comparison_model"
    ].copy()
    naive_baselines = global_primary.loc[
        model_group == "deterministic_naive_baseline"
    ].copy()
    controlled_ablation = global_primary.loc[
        model_group == "controlled_ablation"
    ].copy()
    principal_metrics = {
        "MAE",
        "RMSE",
        "R2",
        "CPC",
        "Log_MAE",
        "Log_RMSE",
        "Surge_F1",
        "Decline_F1",
        "Flow_Weighted_Log_MAE",
        "Direction_Accuracy",
        "Spearman_Rho",
        "Destination_Total_MAE",
        "Destination_Total_RMSE",
        "Destination_Total_WAPE",
        "Destination_Total_Signed_Bias",
        "Destination_Total_Mass_Ratio",
        "WAPE",
    }
    learned_principal = learned_principal.loc[
        learned_principal["Metric"].isin(principal_metrics)
    ]
    learned_comparison = learned_comparison.loc[
        learned_comparison["Metric"].isin(principal_metrics)
    ]
    naive_baselines = naive_baselines.loc[
        naive_baselines["Metric"].isin(principal_metrics)
    ]
    controlled_ablation = controlled_ablation.loc[
        controlled_ablation["Metric"].isin(principal_metrics)
    ]
    per_year = seed_summary.loc[
        (seed_summary.get("Metric_Domain") == "bilateral")
        & (seed_summary.get("Eval_Set") == "Global")
        & (seed_summary.get("Aggregation") == "Year")
        & seed_summary["Metric"].isin(principal_metrics)
    ].copy()
    surge = seed_summary.loc[
        seed_summary["Metric"].astype(str).str.startswith("Surge_")
    ].copy()
    decline = seed_summary.loc[
        seed_summary["Metric"].astype(str).str.startswith("Decline_")
    ].copy()
    comparable = seed_summary.loc[
        seed_summary.get("Metric_Domain") == "comparable_mass"
    ].copy()
    knockouts = controlled_ablation.copy()
    paired_knockouts = paired.loc[
        paired.get("Pairing_Basis")
        == "parent_vs_single_representation_knockout"
    ].copy()
    stochastic = per_seed_metrics.loc[
        ~per_seed_metrics["Seed_Invariant"].astype(bool)
    ].copy()
    deterministic = per_seed_metrics.loc[
        (
            per_seed_metrics["Model_Group"]
            if "Model_Group" in per_seed_metrics
            else pd.Series("", index=per_seed_metrics.index)
        ) == "deterministic_naive_baseline"
    ].copy()
    corridor_sets = seed_summary.loc[
        (seed_summary.get("Metric_Domain") == "bilateral")
        & seed_summary.get("Eval_Set").isin(
            ("Global", "Stable_Corridors", "HighVolume_Corridors", "Shock_Corridors")
        )
    ].copy()
    tables = {
        "learned_principal_models.csv": learned_principal,
        "learned_comparison_models.csv": learned_comparison,
        "controlled_ablation_results.csv": controlled_ablation,
        "deterministic_naive_baselines.csv": naive_baselines,
        "per_year_metrics.csv": per_year,
        "surge_metrics.csv": surge,
        "decline_metrics.csv": decline,
        "bilateral_corridor_set_metrics.csv": corridor_sets,
        "destination_total_diagnostics.csv": (
            pd.DataFrame()
            if destination_total_diagnostics is None
            else destination_total_diagnostics
        ),
        "comparable_mass_metrics.csv": comparable,
        "representation_knockouts.csv": knockouts,
        "paired_parent_minus_knockout.csv": paired_knockouts,
        "stochastic_seed_metrics.csv": stochastic,
        "deterministic_models.csv": deterministic,
        "explicitly_unpaired_comparisons.csv": unpaired,
        "evaluation_inventory.csv": inventory,
        "optional_secondary_ensembles.csv": (
            pd.DataFrame() if ensemble_metrics is None else ensemble_metrics
        ),
        "condition_coverage.csv": (
            pd.DataFrame() if condition_coverage is None else condition_coverage
        ),
    }
    output: dict[str, Mapping[str, str | int]] = {}
    for filename, frame in tables.items():
        path = layout.tables_root / filename
        digest = _write_csv(path, frame)
        output[filename] = {
            "path": path.relative_to(layout.results_root).as_posix(),
            "sha256": digest,
            "row_count": int(len(frame)),
        }
    return output


def generate_plots(
    *,
    layout: EvaluationRunLayout,
    seed_summary: pd.DataFrame,
    paired: pd.DataFrame,
) -> dict[str, Mapping[str, str]]:
    """Derive stable diagnostic PNGs from finalized machine-readable results."""
    primary = (
        seed_summary["Primary_Result"].astype(bool)
        if "Primary_Result" in seed_summary
        else pd.Series(True, index=seed_summary.index)
    )
    groups = (
        seed_summary["Model_Group"]
        if "Model_Group" in seed_summary
        else pd.Series("learned_comparison_model", index=seed_summary.index)
    )
    principal = seed_summary.loc[
        primary
        & groups.isin(
            {
                "learned_principal_model",
                "learned_comparison_model",
                "deterministic_naive_baseline",
            }
        )
    ].copy()
    principal["Model_Group"] = _model_group(principal)
    artifacts: dict[str, Mapping[str, str]] = {}

    global_metrics = principal.loc[
        (principal.get("Metric_Domain") == "bilateral")
        & (principal.get("Eval_Set") == "Global")
        & (principal.get("Aggregation") == "All")
        & (principal.get("Year").astype(str) == "All")
        & principal["Metric"].isin(
            ("MAE", "RMSE", "CPC", "Log_RMSE", "Surge_F1")
        )
    ].copy()
    metric_order = [
        metric
        for metric in ("MAE", "RMSE", "CPC", "Log_RMSE", "Surge_F1")
        if metric in set(global_metrics["Metric"].astype(str))
    ]
    figure, axes = plt.subplots(
        1,
        max(1, len(metric_order)),
        figsize=(4.2 * max(1, len(metric_order)), 4.6),
        squeeze=False,
    )
    if not metric_order:
        axes[0, 0].text(
            0.5, 0.5, "No principal metrics", ha="center", va="center"
        )
        axes[0, 0].set_axis_off()
    for axis, metric in zip(axes[0], metric_order):
        values = global_metrics.loc[
            global_metrics["Metric"] == metric
        ].sort_values("Model_Group")
        errors = values["Sample_SD"].fillna(0.0).to_numpy(dtype=float)
        axis.bar(
            np.arange(len(values)),
            values["Mean"].to_numpy(dtype=float),
            yerr=errors,
            capsize=2,
        )
        axis.set_title(metric)
        axis.set_xticks(np.arange(len(values)))
        axis.set_xticklabels(
            values["Model_Group"].astype(str), rotation=60, ha="right"
        )
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("Principal frozen-model metrics: mean ± sample SD")
    principal_path = layout.plots_root / "principal_model_comparison.png"
    artifacts[principal_path.name] = {
        "path": principal_path.relative_to(layout.results_root).as_posix(),
        "sha256": _write_figure(principal_path, figure),
    }

    per_year = principal.loc[
        (principal.get("Metric_Domain") == "bilateral")
        & (principal.get("Eval_Set") == "Global")
        & (principal.get("Aggregation") == "Year")
        & (principal["Metric"] == "Log_RMSE")
    ].copy()
    figure, axis = plt.subplots(figsize=(8.5, 5.0))
    for model_group, frame in per_year.groupby("Model_Group", sort=True):
        ordered = frame.sort_values("Year")
        axis.plot(
            ordered["Year"].astype(int),
            ordered["Mean"].astype(float),
            marker="o",
            label=model_group,
        )
    axis.set_title("Per-year bilateral Log RMSE")
    axis.set_xlabel("Year")
    axis.set_ylabel("Log RMSE")
    axis.grid(alpha=0.25)
    if not per_year.empty:
        axis.legend(fontsize="small")
    per_year_path = layout.plots_root / "per_year_log_rmse.png"
    artifacts[per_year_path.name] = {
        "path": per_year_path.relative_to(layout.results_root).as_posix(),
        "sha256": _write_figure(per_year_path, figure),
    }

    knockout = paired.loc[
        (
            paired.get("Pairing_Basis")
            == "parent_vs_single_representation_knockout"
        )
        & paired["Metric"].isin(("MAE", "RMSE", "Log_RMSE", "Surge_F1"))
        & paired["Per_Seed_Delta"].notna()
    ].copy()
    knockout_summary = knockout.groupby(
        ["Right_Model_Identity", "Metric"], sort=True, as_index=False
    )["Per_Seed_Delta"].mean()
    figure, axis = plt.subplots(figsize=(10.5, 5.5))
    if knockout_summary.empty:
        axis.text(
            0.5, 0.5, "No knockout comparisons", ha="center", va="center"
        )
        axis.set_axis_off()
    else:
        knockout_summary["Label"] = (
            knockout_summary["Right_Model_Identity"]
            .astype(str)
            .str.rsplit(":", n=1)
            .str[0]
            + " / "
            + knockout_summary["Metric"].astype(str)
        )
        axis.bar(
            np.arange(len(knockout_summary)),
            knockout_summary["Per_Seed_Delta"].astype(float),
        )
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set_xticks(np.arange(len(knockout_summary)))
        axis.set_xticklabels(
            knockout_summary["Label"], rotation=70, ha="right"
        )
        axis.set_ylabel("Parent minus knockout")
        axis.set_title("Lineage-valid representation-knockout deltas")
        axis.grid(axis="y", alpha=0.25)
    knockout_path = layout.plots_root / "representation_knockout_deltas.png"
    artifacts[knockout_path.name] = {
        "path": knockout_path.relative_to(layout.results_root).as_posix(),
        "sha256": _write_figure(knockout_path, figure),
    }
    return artifacts
