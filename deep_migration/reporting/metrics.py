"""Turns forecasts into metrics.

Every metric is a function of a few sums over rows. The whole data, one year, one destination and a
bootstrap sample are therefore all scored with the same definitions.
"""

import numpy as np
import polars as pl

from deep_migration.models import base

# The values that are added up over rows. `row_terms` computes them for every row.
TERMS = (
    "rows",
    "flow",
    "flow_squared",
    "prediction",
    "absolute_error",
    "squared_error",
    "shared_flow",
    "log_absolute_error",
    "log_squared_error",
    "weighted_log_error",
    "surges",
    "surges_forecast",
    "surges_hit",
    "declines",
    "declines_forecast",
    "declines_hit",
)

# The only metrics of a model that forecasts the probability of a surge.
SURGE_METRICS = ("surge_precision", "surge_recall", "surge_f1")

METRICS = (
    "mae",
    "rmse",
    "r2",
    "wape",
    "cpc",
    "log_mae",
    "log_rmse",
    "flow_weighted_log_mae",
    *SURGE_METRICS,
    "decline_precision",
    "decline_recall",
    "decline_f1",
)


def row_terms(forecasts, classifiers):
    """Add to every forecast the values that the metrics sum up.

    Args:
        forecasts: Table [rows] with `model`, `flow`, `previous_flow` and `forecast`. The forecast
            of a classifier is the probability of a surge, otherwise it is a number of migrants.
        classifiers: Names of the models that are classifiers.

    Returns:
        The table [rows] with one float column added for every name in `TERMS`.
    """
    # 1. Read the columns
    flow = forecasts["flow"].to_numpy()  # [rows]
    previous_flow = forecasts["previous_flow"].to_numpy()  # [rows]
    forecast = forecasts["forecast"].to_numpy()  # [rows]
    is_probability = forecasts["model"].is_in(classifiers).to_numpy()  # [rows]

    # 2. Errors. Negative forecasts count as zero migrants, but stay as they are in logs.
    prediction = np.maximum(forecast, 0)  # [rows]
    error = flow - prediction  # [rows]
    log_error = base.log_flow(flow) - base.log_flow(forecast)  # [rows]

    # 3. Surges and declines, as they happened and as they were forecast
    surge = base.is_surge(flow, previous_flow)  # [rows]
    likely_surge = forecast >= base.SURGE_PROBABILITY  # [rows]
    surge_forecast = np.where(is_probability, likely_surge, base.is_surge(forecast, previous_flow))  # [rows]
    decline = base.is_decline(flow, previous_flow)  # [rows]
    decline_forecast = base.is_decline(forecast, previous_flow)  # [rows]

    terms = {
        "rows": np.ones_like(flow),
        "flow": flow,
        "flow_squared": flow**2,
        "prediction": prediction,
        "absolute_error": np.abs(error),
        "squared_error": error**2,
        "shared_flow": np.minimum(flow, prediction),
        "log_absolute_error": np.abs(log_error),
        "log_squared_error": log_error**2,
        "weighted_log_error": flow * np.abs(log_error),
        "surges": surge,
        "surges_forecast": surge_forecast,
        "surges_hit": surge & surge_forecast,
        "declines": decline,
        "declines_forecast": decline_forecast,
        "declines_hit": decline & decline_forecast,
    }  # each [rows]
    return forecasts.with_columns(pl.Series(name, values.astype(float)) for name, values in terms.items())


def metrics_from_sums(sums, surge_only):
    """Compute every metric from summed row terms. This is the one definition of each metric.

    Args:
        sums: A dict from each name in `TERMS` to an array [samples] with one sum per group of rows,
            such as one per year or one per bootstrap replicate.
        surge_only: True for the samples of a classifier, as one bool or an array [samples]. Such
            samples only have the metrics in `SURGE_METRICS`.

    Returns:
        A dict from each name in `METRICS` to an array [samples]. Undefined precision, recall and F1
        are 0, other undefined metrics are NaN.
    """
    # 1. Every metric from the sums
    rows = sums["rows"]  # [samples]
    total_variation = sums["flow_squared"] - sums["flow"] ** 2 / rows  # [samples]
    values = {
        "mae": sums["absolute_error"] / rows,
        "rmse": np.sqrt(sums["squared_error"] / rows),
        "r2": 1 - _ratio(sums["squared_error"], total_variation, np.nan),
        "wape": _ratio(sums["absolute_error"], sums["flow"], np.nan),
        "cpc": _ratio(2 * sums["shared_flow"], sums["flow"] + sums["prediction"], np.nan),
        "log_mae": sums["log_absolute_error"] / rows,
        "log_rmse": np.sqrt(sums["log_squared_error"] / rows),
        "flow_weighted_log_mae": _ratio(sums["weighted_log_error"], sums["flow"], np.nan),
        **_event_metrics(sums, "surge"),
        **_event_metrics(sums, "decline"),
    }  # each [samples]
    # 2. Classifiers forecast no migrants, so only their surge metrics mean anything
    for name in METRICS:
        if name not in SURGE_METRICS:
            values[name] = np.where(surge_only, np.nan, values[name])  # [samples]
    return values


def _event_metrics(sums, event):
    """Return precision, recall and F1 of the surges or the declines.

    Args:
        sums: The summed terms, each [samples].
        event: "surge" or "decline".

    Returns:
        A dict with `<event>_precision`, `<event>_recall` and `<event>_f1`, each [samples].
    """
    hits = sums[f"{event}s_hit"]  # [samples]
    forecast = sums[f"{event}s_forecast"]  # [samples]
    happened = sums[f"{event}s"]  # [samples]
    return {
        f"{event}_precision": _ratio(hits, forecast, 0),
        f"{event}_recall": _ratio(hits, happened, 0),
        f"{event}_f1": _ratio(2 * hits, forecast + happened, 0),
    }


def _ratio(numerator, denominator, undefined):
    """Divide element-wise and use a fixed value where the denominator is zero.

    Args:
        numerator: Array [samples].
        denominator: Array [samples].
        undefined: The result where the denominator is zero.

    Returns:
        Array [samples].
    """
    result = np.full(numerator.shape, undefined, dtype=float)  # [samples]
    return np.divide(numerator, denominator, out=result, where=denominator != 0)  # [samples]


def metrics_table(terms, classifiers):
    """Score every model overall, in every year and for every destination.

    Metrics are computed for each seed and then averaged over the seeds.

    Args:
        terms: The table [rows] made by `row_terms`, with `model`, `seed`, `year`, `destination`.
        classifiers: Names of the models that are classifiers.

    Returns:
        A table in long form with `scope` ("all", "year" or "destination"), `year`, `destination`,
        `model`, `metric`, `mean`, `sd` (empty with one seed), `seeds` and `rows`.
    """
    scopes = [
        _scope_table(terms, classifiers, "all", []),
        _scope_table(terms, classifiers, "year", ["year"]),
        _scope_table(terms, classifiers, "destination", ["destination"]),
    ]
    table = pl.concat(scopes, how="diagonal")
    columns = ["scope", "year", "destination", "model", "metric", "mean", "sd", "seeds", "rows"]
    metric_order = pl.col("metric").cast(pl.Enum(METRICS))
    return table.select(columns).sort("scope", "year", "destination", "model", metric_order)


def _scope_table(terms, classifiers, scope, group):
    """Score every model in the groups of one scope.

    Args:
        terms: The table [rows] made by `row_terms`.
        classifiers: Names of the models that are classifiers.
        scope: Name of the scope.
        group: The columns that split the rows, empty for all rows together.

    Returns:
        The part of `metrics_table` for this scope, without the columns that do not split it.
    """
    # 1. Sum the terms of every model, seed and group, and turn the sums into metrics
    keys = ["model", "seed", *group]
    sums = terms.group_by(keys).agg(pl.col(TERMS).sum())  # [samples, keys + terms]
    totals = {name: sums[name].to_numpy() for name in TERMS}  # each [samples]
    values = metrics_from_sums(totals, sums["model"].is_in(classifiers).to_numpy())  # each [samples]

    # 2. Average over the seeds, in long form with one row per metric
    per_seed = sums.select(*keys, pl.col("rows").cast(pl.Int64)).with_columns(
        pl.Series(name, values[name]) for name in METRICS
    )
    long = per_seed.unpivot(index=[*keys, "rows"], on=list(METRICS), variable_name="metric")
    summary = long.with_columns(pl.col("value").fill_nan(None)).group_by("model", *group, "metric")
    return summary.agg(
        pl.col("value").mean().alias("mean"),
        pl.col("value").std(ddof=1).alias("sd"),
        pl.len().alias("seeds"),
        pl.col("rows").first(),
    ).with_columns(pl.lit(scope).alias("scope"))
