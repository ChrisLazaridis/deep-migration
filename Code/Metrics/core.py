"""
Metrics/core.py
--------------------
Core Metric Implementations for Temporal Migration Networks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import svdvals
from scipy.stats import spearmanr
from sklearn.metrics import (
    max_error,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)

from Evaluation.flow import canonical_log_to_flow, FlowReconstructionError
from Scientific_Protocol.artifacts import ArtifactError

EVALUATION_SET_ORDER = (
    "Global",
    "Stable_Corridors",
    "HighVolume_Corridors",
    "Shock_Corridors",
)


DEFAULT_LOG_SURGE_THRESHOLD = 0.35


def init_metric_history(metric_names: list[str]) -> dict:
    return {name: [] for name in metric_names}


def update_metric_history(history: dict, metrics: dict):
    for k, v in metrics.items():
        if k in history:
            history[k].append(v)


def eval_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Computes regression metrics for real-space flows.
    Expects flattened or matching shape arrays.
    """
    y_t = y_true.flatten()
    y_p = y_pred.flatten()

    mae = mean_absolute_error(y_t, y_p)
    mse = mean_squared_error(y_t, y_p)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_t, y_p) if len(y_t) >= 2 else np.nan
    max_err = max_error(y_t, y_p)

    total_flow = np.sum(y_t)
    if total_flow > 1e-9:
        wape = np.sum(np.abs(y_t - y_p)) / total_flow
    else:
        wape = 0.0

    denom = np.sum(y_t) + np.sum(y_p)
    if denom > 1e-9:
        cpc = 2.0 * np.sum(np.minimum(y_t, y_p)) / denom
    else:
        cpc = 0.0

    mask = y_t > 0
    if np.sum(mask) > 0:
        mre = float(np.mean(np.abs(y_p[mask] - y_t[mask]) / y_t[mask]))
    else:
        mre = 0.0

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "WAPE": wape,
        "CPC": cpc,
        "MRE": mre,
        "Max_Error": max_err,
    }


def eval_total_migrant_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Report total network-flow error with an explicit signed-error convention.

    ``Total_Migrants_Signed_Error`` is prediction minus ground truth.  A
    positive value therefore means the model overshoots total migrants, while
    a negative value means it remains conservative.  The accompanying
    absolute error keeps error magnitude available without losing direction.
    """
    true_total = float(np.sum(np.asarray(y_true, dtype=np.float64)))
    predicted_total = float(np.sum(np.asarray(y_pred, dtype=np.float64)))
    signed_error = predicted_total - true_total
    signed_percent_error = (
        100.0 * signed_error / true_total if abs(true_total) > 1e-9 else 0.0
    )

    if signed_error > 0:
        direction = "Overshoot"
    elif signed_error < 0:
        direction = "Conservative"
    else:
        direction = "Exact"

    return {
        "Total_Migrants_True": true_total,
        "Total_Migrants_Predicted": predicted_total,
        "Total_Migrants_Signed_Error": signed_error,
        "Total_Migrants_Absolute_Error": abs(signed_error),
        "Total_Migrants_Signed_Percent_Error": signed_percent_error,
        "Total_Migrants_Direction": direction,
    }


def eval_log_regression_metrics(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict:
    """Regression metrics in log1p flow space."""
    y_t = y_true_log.flatten()
    y_p = y_pred_log.flatten()

    mse = mean_squared_error(y_t, y_p)
    return {
        "Log_MAE": mean_absolute_error(y_t, y_p),
        "Log_MSE": mse,
        "Log_RMSE": np.sqrt(mse),
        "Log_R2": r2_score(y_t, y_p) if len(y_t) >= 2 else np.nan,
        "Log_Max_Error": max_error(y_t, y_p),
    }


def eval_encoder_quality(Z: np.ndarray) -> dict:
    """Effective Rank & Dimensionality check."""
    Z_c = Z - Z.mean(axis=0)
    s = svdvals(Z_c)

    s_sum = s.sum() + 1e-9
    p = s / s_sum
    entropy = -np.sum(p * np.log(p + 1e-9))
    effective_rank = np.exp(entropy)

    stds = np.std(Z, axis=0)
    dead_neurons = np.sum(stds < 1e-2)
    avg_std = np.mean(stds)

    corr = np.corrcoef(Z.T)
    np.fill_diagonal(corr, 0.0)
    avg_corr = np.mean(np.abs(corr))

    return {
        "Eff_Rank": float(effective_rank),
        "Avg_Std": avg_std,
        "Dead_Dims": dead_neurons,
        "Avg_Corr": avg_corr,
    }


def eval_encoder_temporal(Z_t: np.ndarray, Z_next: np.ndarray) -> dict:
    """Evaluates temporal stability (Cosine Sim & L2 Drift)."""
    norms_t = np.linalg.norm(Z_t, axis=1, keepdims=True) + 1e-9
    norms_next = np.linalg.norm(Z_next, axis=1, keepdims=True) + 1e-9

    Z_t_n = Z_t / norms_t
    Z_next_n = Z_next / norms_next

    cosine_sim = np.sum(Z_t_n * Z_next_n, axis=1)
    avg_cos = float(np.mean(cosine_sim))

    drift = np.linalg.norm(Z_t - Z_next, axis=1)
    avg_drift = float(np.mean(drift))

    return {
        "Temp_CosSim": avg_cos,
        "Temp_L2Dist": avg_drift,
    }


def eval_shock_metrics(
    y_true_shock,
    y_pred_shock,
    threshold=0.35,
    true_flow=None,
    corridor_ids=None,
    top_k=None,
):
    """
    Standard per-year shock metrics + optional Top-K active corridors analysis
    by total inflow mass across the entire test set.
    """
    true_surge = (y_true_shock > threshold).astype(int)
    pred_surge = (y_pred_shock > threshold).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        true_surge, pred_surge, average="binary", zero_division=0
    )

    mask = y_true_shock > threshold
    mass_capture = 0.0
    if np.sum(mask) > 0:
        mass_capture = np.sum(y_pred_shock[mask]) / (np.sum(y_true_shock[mask]) + 1e-8)

    results = {
        "Surge_Precision": precision,
        "Surge_Recall": recall,
        "Surge_F1": f1,
        "Surge_Mass_Capture": mass_capture,
        "Surge_Count_True": int(np.sum(true_surge)),
        "Surge_Count_Pred": int(np.sum(pred_surge)),
        "Threshold": threshold,
    }

    if top_k is not None and true_flow is not None and len(true_flow) == len(y_true_shock):
        df = pd.DataFrame(
            {
                "true_flow": true_flow,
                "true_shock": y_true_shock,
                "pred_shock": y_pred_shock,
            }
        )
        if corridor_ids is not None and len(corridor_ids) == len(y_true_shock):
            df["corridor"] = corridor_ids
        else:
            df["corridor"] = np.arange(len(df))

        top_corridors = (
            df.groupby("corridor")["true_flow"]
            .sum()
            .sort_values(ascending=False)
            .head(top_k)
            .index
        )

        top_df = df[df["corridor"].isin(top_corridors)]

        if len(top_df) > 0:
            t_true = top_df["true_shock"].values
            t_pred = top_df["pred_shock"].values

            t_true_surge = (t_true > threshold).astype(int)
            t_pred_surge = (t_pred > threshold).astype(int)

            p, r, f, _ = precision_recall_fscore_support(
                t_true_surge, t_pred_surge, average="binary", zero_division=0
            )

            m = t_true > threshold
            top_mass_capture = 0.0
            if np.sum(m) > 0:
                top_mass_capture = np.sum(t_pred[m]) / (np.sum(t_true[m]) + 1e-8)

            results.update(
                {
                    f"Top{top_k}_Precision": p,
                    f"Top{top_k}_Recall": r,
                    f"Top{top_k}_F1": f,
                    f"Top{top_k}_Mass_Capture": top_mass_capture,
                    f"Top{top_k}_Count_True": int(np.sum(t_true_surge)),
                    f"Top{top_k}_Count_Pred": int(np.sum(t_pred_surge)),
                }
            )

    return results


def eval_decline_metrics(y_true_change, y_pred_change, threshold=0.35) -> dict:
    """Classify large negative log-flow changes using the locked threshold."""
    true_decline = (np.asarray(y_true_change) < -threshold).astype(int)
    pred_decline = (np.asarray(y_pred_change) < -threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_decline, pred_decline, average="binary", zero_division=0
    )
    return {
        "Decline_Precision": precision,
        "Decline_Recall": recall,
        "Decline_F1": f1,
        "Decline_Count_True": int(true_decline.sum()),
        "Decline_Count_Pred": int(pred_decline.sum()),
    }


def _additional_bilateral_metrics(
    frame: pd.DataFrame,
    *,
    pred_log: np.ndarray,
    prev_log: np.ndarray,
    threshold: float,
) -> dict:
    """Metrics sharing the exact already-filtered bilateral rows."""
    true_log = frame["True_Log"].to_numpy(dtype=np.float64)
    true_flow = frame["True_Flow"].to_numpy(dtype=np.float64)
    weights = float(true_flow.sum())
    delta_true = true_log - prev_log
    delta_pred = pred_log - prev_log
    true_direction = np.sign(delta_true).astype(int)
    pred_direction = np.sign(delta_pred).astype(int)
    if len(true_flow) < 2:
        spearman, status = np.nan, "insufficient_support"
    elif np.all(true_flow == true_flow[0]) or np.all(
        frame["_Pred_Flow"].to_numpy(dtype=np.float64)
        == frame["_Pred_Flow"].iloc[0]
    ):
        spearman, status = np.nan, "constant_input"
    else:
        spearman, status = float(spearmanr(true_flow, frame["_Pred_Flow"].to_numpy(dtype=np.float64)).statistic), "valid"
    return {
        "Flow_Weighted_Log_MAE": (
            float(np.sum(true_flow * np.abs(true_log - pred_log)) / weights)
            if weights > 0
            else np.nan
        ),
        "Flow_Weighted_Log_Weight_Sum": weights,
        "Flow_Weighted_Log_N": int(len(true_flow)),
        "Direction_Accuracy": float(np.mean(true_direction == pred_direction)),
        "Direction_Correct_Count": int(np.sum(true_direction == pred_direction)),
        "Direction_Total_Count": int(len(true_direction)),
        "Direction_True_Increase_Count": int(np.sum(true_direction == 1)),
        "Direction_True_Stable_Count": int(np.sum(true_direction == 0)),
        "Direction_True_Decline_Count": int(np.sum(true_direction == -1)),
        "Direction_Pred_Increase_Count": int(np.sum(pred_direction == 1)),
        "Direction_Pred_Stable_Count": int(np.sum(pred_direction == 0)),
        "Direction_Pred_Decline_Count": int(np.sum(pred_direction == -1)),
        **eval_decline_metrics(delta_true, delta_pred, threshold=threshold),
        "Spearman_Rho": spearman,
        "Spearman_Status": status,
        "Spearman_N": int(len(true_flow)),
    }


def _destination_total_results(
    frame: pd.DataFrame,
    *,
    model: str,
) -> tuple[pd.DataFrame, dict]:
    """Aggregate eligible bilateral rows to destination-year diagnostics."""
    prediction = f"Pred_Flow_{model}"
    rows = []
    for (year, destination), group in frame.groupby(
        ["Year", "Destination"], sort=True, observed=True
    ):
        truth = float(group["True_Flow"].sum())
        predicted = float(group[prediction].sum())
        signed = predicted - truth
        rows.append(
            {
                "Model": model,
                "Year": int(year),
                "Destination": destination,
                "True_Destination_Total": truth,
                "Predicted_Destination_Total": predicted,
                "Destination_Total_Signed_Error": signed,
                "Destination_Total_Absolute_Error": abs(signed),
                "Destination_Total_Relative_Error": (
                    signed / truth if truth > 0 else np.nan
                ),
                "Corridor_Count": int(len(group)),
            }
        )
    diagnostics = pd.DataFrame(rows)
    if diagnostics.empty:
        return diagnostics, {}
    residual = diagnostics["Destination_Total_Signed_Error"].to_numpy(dtype=float)
    truth = diagnostics["True_Destination_Total"].to_numpy(dtype=float)
    predicted = diagnostics["Predicted_Destination_Total"].to_numpy(dtype=float)
    total_truth = float(truth.sum())
    return diagnostics, {
        "Destination_Total_MAE": float(np.abs(residual).mean()),
        "Destination_Total_RMSE": float(np.sqrt(np.mean(residual ** 2))),
        "Destination_Total_WAPE": (
            float(np.abs(residual).sum() / total_truth)
            if total_truth > 0
            else np.nan
        ),
        "Destination_Total_Signed_Bias": float(residual.mean()),
        "Destination_Total_Mass_Ratio": (
            float(predicted.sum() / total_truth) if total_truth > 0 else np.nan
        ),
        "Destination_Total_N": int(len(diagnostics)),
    }


def build_evaluation_sets(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Builds the standard global and corridor-archetype evaluation sets."""
    if "True_Log_Surge" in df:
        log_surge = df["True_Log_Surge"]
    else:
        log_surge = df["True_Log"] - df["Prev_Log"]

    corridor_stats = (
        df.assign(_True_Log_Surge=log_surge)
        .groupby("Corridor")
        .agg(
            Total_Flow=("True_Flow", "sum"),
            Variance_Flow=("True_Flow", "var"),
            Max_Log_Surge=("_True_Log_Surge", "max"),
        )
        .reset_index()
        .fillna(0)
    )

    top_100_volume = corridor_stats.nlargest(100, "Total_Flow")["Corridor"].tolist()
    top_100_shock = corridor_stats.nlargest(100, "Max_Log_Surge")["Corridor"].tolist()
    active_corridors = corridor_stats[corridor_stats["Total_Flow"] >= 100]
    top_100_stable = active_corridors.nsmallest(100, "Variance_Flow")["Corridor"].tolist()

    return {
        "Global": df,
        "Stable_Corridors": df[df["Corridor"].isin(top_100_stable)],
        "HighVolume_Corridors": df[df["Corridor"].isin(top_100_volume)],
        "Shock_Corridors": df[df["Corridor"].isin(top_100_shock)],
    }


def _per_corridor_frame(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Select explicit bilateral-metric eligibility; never blanket-drop NaNs."""
    frame = df.copy()
    if "Per_Corridor_Eval_Eligible" in frame:
        frame = frame.loc[frame["Per_Corridor_Eval_Eligible"].astype(bool)].copy()
    required = ["True_Flow", "True_Log", "Prev_Flow", "Prev_Log"]
    for model in models:
        required.extend([f"Pred_Flow_{model}", f"Pred_Log_{model}"])
    missing = [column for column in required if column not in frame]
    if missing:
        raise KeyError(f"Per-corridor metrics are missing required columns: {missing}")
    for column in required:
        if not np.all(np.isfinite(frame[column].to_numpy(dtype=float))):
            raise AssertionError(
                f"Per-corridor metric input {column} is non-finite after explicit eligibility filtering."
            )
    for model in models:
        try:
            canonical = canonical_log_to_flow(
                frame[f"Pred_Log_{model}"].to_numpy(dtype=np.float64),
                context=f"{model} ordinary evaluation",
            )
        except FlowReconstructionError as exc:
            raise ArtifactError(str(exc)) from exc
        supplied = frame[f"Pred_Flow_{model}"].to_numpy(dtype=np.float64)
        if not np.allclose(supplied, canonical, rtol=1e-12, atol=1e-12, equal_nan=True):
            raise ArtifactError(
                f"{model}: predicted flow is not canonical log-to-flow output."
            )
        frame[f"Pred_Flow_{model}"] = canonical
    if "Used_Recursive_Lag" in frame and frame["Used_Recursive_Lag"].astype(bool).any():
        raise AssertionError("A recursively predicted lag reached a bilateral metric.")
    return frame


def _calculate_model_metrics(frame: pd.DataFrame, model: str, threshold: float) -> dict:
    pred_flow_col = f"Pred_Flow_{model}"
    pred_log_col = f"Pred_Log_{model}"
    prev_log = (
        frame["Prev_Log"].values
        if "Prev_Log" in frame
        else np.log1p(frame["Prev_Flow"].values)
    )

    metrics = eval_regression_metrics(
        frame["True_Flow"].values,
        frame[pred_flow_col].values,
    )
    metrics.update(
        eval_total_migrant_metrics(
            frame["True_Flow"].values,
            frame[pred_flow_col].values,
        )
    )
    metrics.update(
        eval_log_regression_metrics(
            frame["True_Log"].values,
            frame[pred_log_col].values,
        )
    )
    metrics.update(
        eval_shock_metrics(
            frame["True_Log"].values - prev_log,
            frame[pred_log_col].values - prev_log,
            threshold=threshold,
            true_flow=frame["True_Flow"].values,
            corridor_ids=frame["Corridor"].values,
            top_k=min(1000, len(frame)),
        )
    )
    metric_frame = frame.assign(_Pred_Flow=frame[pred_flow_col].to_numpy(dtype=float))
    metrics.update(
        _additional_bilateral_metrics(
            metric_frame,
            pred_log=frame[pred_log_col].to_numpy(dtype=np.float64),
            prev_log=np.asarray(prev_log, dtype=np.float64),
            threshold=threshold,
        )
    )
    return metrics


def calculate_all_results(
    df: pd.DataFrame,
    models: list[str],
    threshold: float = 0.35,
    include_corridor_metrics: bool = True,
) -> dict[str, pd.DataFrame | dict[str, pd.DataFrame]]:
    """
    One-call evaluation entrypoint.

    Expected columns:
    Year, Corridor, True_Flow, True_Log, Prev_Flow, Prev_Log,
    plus Pred_Flow_<model> and Pred_Log_<model> for every model.

    Surge_* columns are the single canonical surge report and are computed in
    log-delta space: log1p(flow_t) - log1p(flow_t_minus_1).
    """
    metric_frame = _per_corridor_frame(df, models)
    eval_sets = build_evaluation_sets(metric_frame)
    metric_rows = []
    diagnostic_frames = []
    corridor_rows = []
    destination_diagnostic_frames = []

    for set_name in EVALUATION_SET_ORDER:
        subset = eval_sets[set_name]
        if len(subset) == 0:
            continue

        diag = subset.copy()
        diag["Eval_Set"] = set_name
        diagnostic_frames.append(diag)

        for model in models:
            all_metrics = _calculate_model_metrics(subset, model, threshold)
            if "Destination" in subset:
                destination_diagnostics, destination_metrics = _destination_total_results(
                    subset, model=model
                )
                if not destination_diagnostics.empty:
                    destination_diagnostics["Eval_Set"] = set_name
                    destination_diagnostic_frames.append(destination_diagnostics)
                    all_metrics.update(destination_metrics)
            all_metrics.update(
                {
                    "Eval_Set": set_name,
                    "Aggregation": "All",
                    "Model": model,
                    "Year": "All",
                    "N": len(subset),
                }
            )
            metric_rows.append(all_metrics)

            for year, year_frame in subset.groupby("Year", sort=True):
                year_metrics = _calculate_model_metrics(year_frame, model, threshold)
                if "Destination" in year_frame:
                    _, destination_year_metrics = _destination_total_results(
                        year_frame, model=model
                    )
                    year_metrics.update(destination_year_metrics)
                year_metrics.update(
                    {
                        "Eval_Set": set_name,
                        "Aggregation": "Year",
                        "Model": model,
                        "Year": int(year),
                        "N": len(year_frame),
                    }
                )
                metric_rows.append(year_metrics)

            if include_corridor_metrics and set_name == "Global":
                for corridor, corridor_frame in subset.groupby("Corridor", sort=False):
                    if len(corridor_frame) < 2:
                        continue
                    c_metrics = _calculate_model_metrics(corridor_frame, model, threshold)
                    c_metrics.update(
                        {
                            "Eval_Set": set_name,
                            "Aggregation": "Corridor",
                            "Model": model,
                            "Corridor": corridor,
                            "N": len(corridor_frame),
                        }
                    )
                    corridor_rows.append(c_metrics)

    diagnostics = (
        pd.concat(diagnostic_frames, ignore_index=True)
        if diagnostic_frames
        else pd.DataFrame()
    )

    return {
        "metrics": pd.DataFrame(metric_rows),
        "diagnostics": diagnostics,
        "corridor_metrics": pd.DataFrame(corridor_rows),
        "destination_total_diagnostics": (
            pd.concat(destination_diagnostic_frames, ignore_index=True)
            if destination_diagnostic_frames
            else pd.DataFrame()
        ),
        "sets": eval_sets,
    }


def _world_summary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """World-total metrics with names isolated from bilateral regression metrics."""
    true = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    if len(true) == 0 or not np.all(np.isfinite(true)) or not np.all(np.isfinite(pred)):
        raise AssertionError("World-total metrics require finite destination-year totals.")
    residual = pred - true
    denominator = true.sum()
    cpc_denom = true.sum() + pred.sum()
    return {
        "World_MAE": float(np.mean(np.abs(residual))),
        "World_MSE": float(np.mean(residual ** 2)),
        "World_RMSE": float(np.sqrt(np.mean(residual ** 2))),
        "World_R2": float(r2_score(true, pred)) if len(true) >= 2 else np.nan,
        "World_WAPE": float(np.abs(residual).sum() / denominator) if denominator > 0 else np.nan,
        "World_CPC": float(2.0 * np.minimum(true, pred).sum() / cpc_denom) if cpc_denom > 0 else np.nan,
        "World_Mass_Ratio": float(pred.sum() / denominator) if denominator > 0 else np.nan,
    }


def calculate_world_total_results(
    ledger: pd.DataFrame,
    models: list[str],
) -> dict[str, pd.DataFrame]:
    """Evaluate OECD World totals separately from bilateral corridor truth.

    The ledger must contain one row for every inference-eligible nationality
    cell.  Missing bilateral truth is allowed here because predictions still
    enter the destination total; World truth never comes from bilateral sums.
    """
    required = {
        "Year", "Destination", "World_Total", "World_Total_Available",
        "Inference_Eligible", "World_Mass_Eval_Eligible",
    }
    missing = sorted(required - set(ledger.columns))
    if missing:
        raise KeyError(f"World-total evaluation is missing ledger columns: {missing}")

    diagnostics = []
    metric_rows = []
    destination_sets_by_year = {}
    for model in models:
        pred_col = f"Pred_Flow_{model}"
        if pred_col not in ledger:
            raise KeyError(f"World-total evaluation lacks {pred_col}.")
        frame = ledger.loc[
            ledger["Inference_Eligible"].astype(bool)
            & ledger["World_Mass_Eval_Eligible"].astype(bool)
            & ledger["World_Total_Available"].astype(bool)
        ].copy()
        if frame.empty:
            continue
        if not np.all(np.isfinite(frame[pred_col].to_numpy(dtype=float))):
            raise AssertionError(f"{model}: an inference-eligible prediction is missing from World mass.")
        grouped = frame.groupby(["Year", "Destination"], sort=True, observed=True)
        model_rows = []
        for (year, destination), group in grouped:
            truth = group["World_Total"].to_numpy(dtype=float)
            if not np.all(np.isfinite(truth)) or not np.allclose(truth, truth[0], rtol=0, atol=0):
                raise AssertionError(f"{model}: inconsistent World truth for {year}/{destination}.")
            predicted = float(group[pred_col].sum())
            if not np.isfinite(predicted):
                raise AssertionError(f"{model}: non-finite destination mass for {year}/{destination}.")
            row = {
                "Model": model,
                "Year": int(year),
                "Destination": destination,
                "True_World_Inflow": float(truth[0]),
                "Predicted_Total_Inflow": predicted,
                "Absolute_Error": abs(predicted - float(truth[0])),
                "Relative_Error": (
                    abs(predicted - float(truth[0])) / float(truth[0])
                    if truth[0] > 0 else np.nan
                ),
                "Mass_Ratio": predicted / float(truth[0]) if truth[0] > 0 else np.nan,
                "Bilateral_Targets_Observed": int(group.get("Target_Observed", pd.Series(False, index=group.index)).sum()),
                "Bilateral_Targets_Missing": int((~group.get("Target_Observed", pd.Series(False, index=group.index)).astype(bool)).sum()),
                "Predictions_Included": int(len(group)),
                "Recursive_Predictions_Included": int(group.get("Used_Recursive_Lag", pd.Series(False, index=group.index)).astype(bool).sum()),
            }
            diagnostics.append(row)
            model_rows.append(row)
        destination_frame = pd.DataFrame(model_rows)
        if destination_frame.duplicated(["Model", "Year", "Destination"]).any():
            raise AssertionError("Duplicate model/destination/year World aggregate rows.")
        metric_rows.append({
            "Metric_Level": "DestinationYear",
            "Aggregation": "All",
            "Year": "All",
            "Model": model,
            "N": len(destination_frame),
            **_world_summary_metrics(
                destination_frame["True_World_Inflow"].to_numpy(),
                destination_frame["Predicted_Total_Inflow"].to_numpy(),
            ),
        })
        for year, year_frame in destination_frame.groupby("Year", sort=True):
            destination_set = tuple(sorted(year_frame["Destination"].tolist()))
            prior = destination_sets_by_year.setdefault(int(year), destination_set)
            if prior != destination_set:
                raise AssertionError(f"Models use different World-total destinations in {year}.")
            true = year_frame["True_World_Inflow"].to_numpy()
            pred = year_frame["Predicted_Total_Inflow"].to_numpy()
            metric_rows.append({
                "Metric_Level": "GlobalYear",
                "Aggregation": "Year",
                "Year": int(year),
                "Model": model,
                "N": len(year_frame),
                "True_Global_Inflow": float(true.sum()),
                "Predicted_Global_Inflow": float(pred.sum()),
                "Global_Absolute_Error": float(abs(pred.sum() - true.sum())),
                "Global_Percentage_Error": float(abs(pred.sum() - true.sum()) / true.sum()) if true.sum() > 0 else np.nan,
                "World_Mass_Ratio": float(pred.sum() / true.sum()) if true.sum() > 0 else np.nan,
                **_world_summary_metrics(true, pred),
            })
        true = destination_frame["True_World_Inflow"].to_numpy()
        pred = destination_frame["Predicted_Total_Inflow"].to_numpy()
        metric_rows.append({
            "Metric_Level": "PooledFiveYear",
            "Aggregation": "Pooled",
            "Year": "2019-2023",
            "Model": model,
            "N": len(destination_frame),
            "True_Global_Inflow": float(true.sum()),
            "Predicted_Global_Inflow": float(pred.sum()),
            "Global_Absolute_Error": float(abs(pred.sum() - true.sum())),
            "Global_Percentage_Error": float(abs(pred.sum() - true.sum()) / true.sum()) if true.sum() > 0 else np.nan,
            "World_Mass_Ratio": float(pred.sum() / true.sum()) if true.sum() > 0 else np.nan,
        })
    return {
        "destination_year": pd.DataFrame(diagnostics),
        "metrics": pd.DataFrame(metric_rows),
    }


def _comparable_mass_summary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Comparable-mass metrics for destination-year observations only."""
    true = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    if len(true) == 0 or not np.all(np.isfinite(true)) or not np.all(np.isfinite(pred)):
        raise AssertionError("Comparable mass metrics require finite destination-year totals.")
    residual = pred - true
    denominator = float(true.sum())
    cpc_denominator = float(true.sum() + pred.sum())
    return {
        "Comparable_Mass_MAE": float(np.abs(residual).mean()),
        "Comparable_Mass_MSE": float(np.mean(residual ** 2)),
        "Comparable_Mass_RMSE": float(np.sqrt(np.mean(residual ** 2))),
        "Comparable_Mass_R2": float(r2_score(true, pred)) if len(true) >= 2 else np.nan,
        "Comparable_Mass_WAPE": float(np.abs(residual).sum() / denominator) if denominator > 0 else np.nan,
        "Comparable_Mass_CPC": (
            float(2.0 * np.minimum(true, pred).sum() / cpc_denominator)
            if cpc_denominator > 0
            else np.nan
        ),
        "Comparable_Mass_Ratio": float(pred.sum() / denominator) if denominator > 0 else np.nan,
    }


def _comparable_mass_global_row(
    frame: pd.DataFrame,
    *,
    model: str,
    truth_source: str,
    level: str,
    year: int | str,
) -> dict:
    """Aggregate comparable mass without mixing per-destination prediction masks."""
    true = frame["Mass_Truth"].to_numpy(dtype=np.float64)
    pred = frame["Predicted_Comparable_Mass"].to_numpy(dtype=np.float64)
    if len(frame) == 0:
        raise AssertionError("Comparable mass aggregation received no destination-year rows.")
    true_total = float(true.sum())
    pred_total = float(pred.sum())
    signed_error = pred_total - true_total
    complete_count = int((frame["Mass_Truth_Source"] == "complete_bilateral_sum").sum())
    fallback_count = int(
        (frame["Mass_Truth_Source"] == "world_fallback_incomplete_bilateral").sum()
    )
    summary = _comparable_mass_summary_metrics(true, pred)
    return {
        "Metric_Level": level,
        "Truth_Source": truth_source,
        "Year": year,
        "Model": model,
        "N": int(len(frame)),
        "N_Destinations": int(len(frame)),
        "True_Comparable_Total": true_total,
        "Predicted_Comparable_Total": pred_total,
        "Signed_Error": signed_error,
        "Absolute_Error": abs(signed_error),
        "Percentage_Error": 100.0 * signed_error / true_total if true_total > 0 else np.nan,
        "Comparable_Mass_Ratio": pred_total / true_total if true_total > 0 else np.nan,
        "Complete_Bilateral_Sum_Destinations": complete_count,
        "World_Fallback_Incomplete_Bilateral_Destinations": fallback_count,
        # A single global total cannot identify an R2. The destination-year
        # metrics above retain a meaningful R2 where there are at least two rows.
        "Comparable_Mass_R2": np.nan,
        "Comparable_Mass_MAE": summary["Comparable_Mass_MAE"],
        "Comparable_Mass_MSE": summary["Comparable_Mass_MSE"],
        "Comparable_Mass_RMSE": summary["Comparable_Mass_RMSE"],
        "Comparable_Mass_WAPE": summary["Comparable_Mass_WAPE"],
        "Comparable_Mass_CPC": summary["Comparable_Mass_CPC"],
    }


def calculate_comparable_mass_results(
    ledger: pd.DataFrame,
    models: list[str],
) -> dict[str, pd.DataFrame]:
    """Evaluate the artifact-defined hybrid bilateral/World comparable mass.

    Pre-test expected-nationality rows determine complete reporting only. A
    complete destination-year compares predictions and truth over the same
    current-year observed legitimate-country rows. Incomplete reporting instead compares
    full-inference-mask predictions with the raw OECD World/Total value. The
    protocol is fixed in the graph artifacts, so every model is required to
    use exactly the same destination-year truth and masks.
    """
    required = {
        "Year", "Destination", "Mass_Truth", "Mass_Truth_Available",
        "Mass_Truth_Source", "Mass_Prediction_Eligible", "Mass_Prediction_Mask_Type",
        "Expected_Corridor_Count", "Observed_Expected_Corridor_Count",
        "Missing_Expected_Corridor_Count", "Expected_Bilateral_Corridor",
        "Current_Year_Observed_Country", "Current_Year_Observed_Corridor_Count",
    }
    missing = sorted(required - set(ledger.columns))
    if missing:
        raise KeyError(f"Comparable mass evaluation is missing ledger columns: {missing}")

    diagnostics: list[dict] = []
    metric_rows: list[dict] = []
    global_by_year: list[dict] = []
    reference_signature: dict[int, pd.DataFrame] = {}
    sources = ("complete_bilateral_sum", "world_fallback_incomplete_bilateral")

    for model in models:
        pred_col = f"Pred_Flow_{model}"
        if pred_col not in ledger:
            raise KeyError(f"Comparable mass evaluation lacks {pred_col}.")
        selected = ledger.loc[
            ledger["Mass_Truth_Available"].astype(bool)
            & ledger["Mass_Prediction_Eligible"].astype(bool)
        ].copy()
        if selected.empty:
            continue
        if not np.all(np.isfinite(selected[pred_col].to_numpy(dtype=float))):
            raise AssertionError(f"{model}: a comparable-mass prediction is non-finite.")

        model_rows = []
        for (year, destination), group in selected.groupby(["Year", "Destination"], sort=True, observed=True):
            static_columns = [
                "Mass_Truth", "Mass_Truth_Available", "Mass_Truth_Source",
                "Mass_Prediction_Mask_Type", "Expected_Corridor_Count",
                "Observed_Expected_Corridor_Count", "Missing_Expected_Corridor_Count",
                "Current_Year_Observed_Corridor_Count",
            ]
            for column in static_columns:
                values = group[column]
                if column == "Mass_Truth":
                    values = values.to_numpy(dtype=float)
                    consistent = np.all(np.isfinite(values)) and np.allclose(values, values[0], rtol=0, atol=0)
                else:
                    consistent = values.nunique(dropna=False) == 1
                if not consistent:
                    raise AssertionError(
                        f"{model}: inconsistent comparable mass {column} for {year}/{destination}."
                    )
            source = str(group["Mass_Truth_Source"].iloc[0])
            if source not in sources:
                raise AssertionError(f"{model}: unavailable mass source entered metric rows.")
            mask_type = str(group["Mass_Prediction_Mask_Type"].iloc[0])
            expected_count = int(group["Expected_Corridor_Count"].iloc[0])
            if source == "complete_bilateral_sum":
                if mask_type != "current_year_observed_country_mask":
                    raise AssertionError("Complete bilateral mass used the wrong prediction mask.")
                current_observed_count = int(group["Current_Year_Observed_Corridor_Count"].iloc[0])
                if (
                    not group["Current_Year_Observed_Country"].astype(bool).all()
                    or len(group) != current_observed_count
                ):
                    raise AssertionError(
                        "Complete bilateral mass must use every and only current-year observed country rows."
                    )
            else:
                if mask_type != "inference_edge_mask":
                    raise AssertionError("World fallback mass used the wrong prediction mask.")
            row = {
                "Model": model,
                "Year": int(year),
                "Destination": destination,
                "Mass_Truth": float(group["Mass_Truth"].iloc[0]),
                "Mass_Truth_Source": source,
                "Mass_Prediction_Mask_Type": mask_type,
                "Predicted_Comparable_Mass": float(group[pred_col].sum()),
                "Expected_Corridor_Count": expected_count,
                "Observed_Expected_Corridor_Count": int(group["Observed_Expected_Corridor_Count"].iloc[0]),
                "Missing_Expected_Corridor_Count": int(group["Missing_Expected_Corridor_Count"].iloc[0]),
                "Current_Year_Observed_Corridor_Count": int(
                    group["Current_Year_Observed_Corridor_Count"].iloc[0]
                ),
                "Predictions_Included": int(len(group)),
                "Expected_Corridors_Included": int(group["Expected_Bilateral_Corridor"].astype(bool).sum()),
                "Current_Year_Observed_Corridors_Included": int(
                    group["Current_Year_Observed_Country"].astype(bool).sum()
                ),
            }
            row["Signed_Error"] = row["Predicted_Comparable_Mass"] - row["Mass_Truth"]
            row["Absolute_Error"] = abs(row["Signed_Error"])
            row["Percentage_Error"] = (
                100.0 * row["Signed_Error"] / row["Mass_Truth"]
                if row["Mass_Truth"] > 0
                else np.nan
            )
            row["Comparable_Mass_Ratio"] = (
                row["Predicted_Comparable_Mass"] / row["Mass_Truth"]
                if row["Mass_Truth"] > 0
                else np.nan
            )
            diagnostics.append(row)
            model_rows.append(row)

        destination_frame = pd.DataFrame(model_rows)
        if destination_frame.duplicated(["Model", "Year", "Destination"]).any():
            raise AssertionError("Duplicate model/destination/year comparable-mass rows.")
        for year, year_frame in destination_frame.groupby("Year", sort=True):
            signature = year_frame[
                [
                    "Destination", "Mass_Truth", "Mass_Truth_Source", "Mass_Prediction_Mask_Type",
                    "Expected_Corridor_Count", "Observed_Expected_Corridor_Count",
                    "Missing_Expected_Corridor_Count", "Current_Year_Observed_Corridor_Count",
                    "Predictions_Included",
                ]
            ].sort_values("Destination").reset_index(drop=True)
            prior = reference_signature.setdefault(int(year), signature)
            if not prior.equals(signature):
                raise AssertionError(f"Models use different comparable-mass truth or masks in {year}.")

        for truth_source in (*sources, "Hybrid_Comparable_Mass"):
            source_frame = (
                destination_frame
                if truth_source == "Hybrid_Comparable_Mass"
                else destination_frame.loc[destination_frame["Mass_Truth_Source"] == truth_source]
            )
            if source_frame.empty:
                continue
            metric_rows.append({
                "Metric_Level": "DestinationYear",
                "Truth_Source": truth_source,
                "Year": "All",
                "Model": model,
                "N": int(len(source_frame)),
                **_comparable_mass_summary_metrics(
                    source_frame["Mass_Truth"].to_numpy(),
                    source_frame["Predicted_Comparable_Mass"].to_numpy(),
                ),
            })
            for year, year_frame in source_frame.groupby("Year", sort=True):
                row = _comparable_mass_global_row(
                    year_frame,
                    model=model,
                    truth_source=truth_source,
                    level="GlobalYear",
                    year=int(year),
                )
                metric_rows.append(row)
                global_by_year.append(row)
            metric_rows.append(
                _comparable_mass_global_row(
                    source_frame,
                    model=model,
                    truth_source=truth_source,
                    level="PooledFiveYear",
                    year="2019-2023",
                )
            )

    return {
        "destination_year": pd.DataFrame(diagnostics),
        "metrics": pd.DataFrame(metric_rows),
        "global_by_year": pd.DataFrame(global_by_year),
    }
