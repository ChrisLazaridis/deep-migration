"""Compares the trained models of a dataset on its evaluation years."""

import dataclasses

import numpy as np
import polars as pl

from deep_migration import registry
from deep_migration.data import dataset as datasets
from deep_migration.models import base
from deep_migration.models import training
from deep_migration.models import tuning
from deep_migration.reporting import metrics
from deep_migration.reporting import plots


@dataclasses.dataclass
class Comparison:
    """The result of `compare`.

    Attributes:
        metrics: The table of `metrics.metrics_table`.
        differences: The table of `differences`.
        not_trained: Names of the registered models that have no complete set of fitted files.
    """

    metrics: pl.DataFrame
    differences: pl.DataFrame
    not_trained: list[str]


def compare(dataset, reference, device):
    """Score all trained models, and write the tables and plots to the report folder.

    A model counts as trained if it has a fitted file for every evaluation year and seed.

    Args:
        dataset: The `Dataset`.
        reference: Name of the model the others are compared with.
        device: Where to compute, such as "cpu" or "cuda:0".

    Returns:
        A `Comparison`.

    Raises:
        ValueError: If no model, or not the reference model, has been trained.
    """
    # 1. Find the models to compare
    names = list(registry.models())
    trained = [name for name in names if is_trained(dataset, name)]
    if not trained:
        raise ValueError(f"No model has been trained on '{dataset.name}' yet. Run train first.")
    if reference not in trained:
        raise ValueError(
            f"The reference model '{reference}' has not been trained on '{dataset.name}'. "
            f"Run train first, or choose from: {', '.join(trained)}."
        )
    classifiers = [name for name in trained if issubclass(registry.get_model(name), base.SurgeClassifier)]

    # 2. Forecast and score
    forecasts = pl.concat([forecast_model(dataset, name, device) for name in trained])
    terms = metrics.row_terms(forecasts, classifiers)  # [rows, columns + terms]
    table = metrics.metrics_table(terms, classifiers)
    paired = differences(terms, reference, classifiers)

    # 3. Write the report
    folder = registry.report_folder(dataset.name)
    folder.mkdir(parents=True, exist_ok=True)
    table.write_parquet(folder / "metrics.parquet")
    paired.write_parquet(folder / "differences.parquet")
    plots.draw(table, reference, folder)
    return Comparison(table, paired, [name for name in names if name not in trained])


def is_trained(dataset, name):
    """Return whether a model has a fitted file for every evaluation year and seed."""
    return all(
        training.fitted_model_path(dataset.name, name, year, seed).exists()
        for year in dataset.split.evaluation_years
        for seed in training.seeds_of(registry.get_model(name))
    )


def forecast_model(dataset, name, device):
    """Forecast every evaluation year with every seed of a trained model.

    Args:
        dataset: The `Dataset`.
        name: Name of the model.
        device: Where to compute, such as "cpu" or "cuda:0".

    Returns:
        A table with `model`, `seed`, `origin`, `destination`, `year`, `flow`, `previous_flow` and
        `forecast`, with one row per seed and scored row.
    """
    # 1. One fitted model per evaluation year and seed
    model_class = registry.get_model(name)
    tables = []
    for year in dataset.split.evaluation_years:
        scored = dataset.scored_rows(year)  # [scored_rows, columns]
        for seed in training.seeds_of(model_class):
            model = model_class.load(training.fitted_model_path(dataset.name, name, year, seed))
            model.device = device
            rows = dataset.forecast_rows(model, year)  # [rows, columns]
            forecast = pl.Series("forecast", model.predict(rows), dtype=pl.Float64)  # [rows]
            # 2. All active corridors are forecast, only the scored rows are kept
            forecasts = rows.select(datasets.CORRIDOR).with_columns(forecast)
            table = scored.join(forecasts, on=datasets.CORRIDOR, how="left", maintain_order="left")
            tables.append(table.select(pl.lit(name).alias("model"), pl.lit(seed).alias("seed"), pl.all()))
    return pl.concat(tables)


def draw_counts(corridor_count):
    """Count how often the bootstrap draws every corridor.

    Args:
        corridor_count: Number of corridors.

    Returns:
        Array [replicates, corridors] that says how often each corridor is in each replicate.
    """
    draws = tuning.bootstrap_draws(corridor_count)  # [replicates, corridors]
    return np.stack([np.bincount(draw, minlength=corridor_count) for draw in draws])  # [replicates, corridors]


def weighted_metrics(model_terms, corridors, weights, surge_only):
    """Score one model on weighted sets of corridors, averaged over its seeds.

    Args:
        model_terms: The rows of one model from `metrics.row_terms`.
        corridors: Table [corridors] with `origin` and `destination`, the order of the weights.
        weights: Array [samples, corridors] that says how often each corridor counts.
        surge_only: True if the model is a classifier.

    Returns:
        A dict from metric name to an array [samples].
    """
    per_seed = []
    for seed_terms in model_terms.partition_by("seed"):
        sums = seed_terms.group_by(datasets.CORRIDOR).agg(pl.col(metrics.TERMS).sum())
        sums = corridors.join(sums, on=datasets.CORRIDOR, how="left", maintain_order="left")
        totals = weights @ sums.select(metrics.TERMS).to_numpy()  # [samples, terms]
        columns = dict(zip(metrics.TERMS, totals.T))  # each [samples]
        per_seed.append(metrics.metrics_from_sums(columns, surge_only))
    return {name: np.mean([values[name] for values in per_seed], axis=0) for name in metrics.METRICS}  # each [samples]


def differences(terms, reference, classifiers):
    """Compare every model with the reference, over all evaluation years together.

    The interval comes from a paired bootstrap over corridors: every model is scored on the same
    resampled corridors.

    Args:
        terms: The table made by `metrics.row_terms` for all models, including the reference.
        reference: Name of the reference model.
        classifiers: Names of the models that are classifiers.

    Returns:
        A table with `model`, `reference`, `metric`, `difference` (model minus reference), and
        `lower` and `upper`, the bounds of its 95% interval. They are empty where one of the two
        models does not have the metric.
    """
    # 1. The first weight row counts every corridor once, the others are the bootstrap replicates
    corridors = terms.select(datasets.CORRIDOR).unique().sort(datasets.CORRIDOR)  # [corridors, 2]
    weights = np.vstack([np.ones(len(corridors)), draw_counts(len(corridors))])  # [1 + replicates, corridors]

    # 2. Score every model on the same weights
    names = terms["model"].unique(maintain_order=True).to_list()
    values = {}
    for name in names:
        model_terms = terms.filter(pl.col("model") == name)
        values[name] = weighted_metrics(model_terms, corridors, weights, name in classifiers)

    # 3. Subtract the reference
    records = []
    for name in names:
        if name == reference:
            continue
        for metric in metrics.METRICS:
            difference = values[name][metric] - values[reference][metric]  # [1 + replicates]
            lower, upper = np.quantile(difference[1:], [0.025, 0.975])  # scalars
            records.append((name, reference, metric, difference[0], lower, upper))
    schema = {
        "model": pl.String,
        "reference": pl.String,
        "metric": pl.String,
        "difference": pl.Float64,
        "lower": pl.Float64,
        "upper": pl.Float64,
    }
    return pl.DataFrame(records, schema=schema, orient="row").fill_nan(None)
