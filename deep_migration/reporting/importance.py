"""Shows which inputs the boosted trees use for their forecasts of the evaluation years."""

import numpy as np
import polars as pl

from deep_migration import registry
from deep_migration.data import dataset as datasets
from deep_migration.models import training
from deep_migration.reporting import comparison
from deep_migration.reporting import plots

# The model whose inputs are explained.
MODEL = "boosted_trees"
# The columns that say which forecast a row of contributions belongs to.
ROW_KEYS = [*datasets.CORRIDOR, "year"]


def explain(dataset):
    """Write how much every input moves the forecasts of the trained boosted trees.

    The report folder gets `contributions.parquet`, `importance.parquet` and `importance.png`.

    Args:
        dataset: The `Dataset`.

    Returns:
        The table of `importance_table`.

    Raises:
        ValueError: If the boosted trees have not been trained on the dataset.
    """
    # 1. Explain every evaluation year
    if not comparison.is_trained(dataset, MODEL):
        raise ValueError(f"'{MODEL}' has not been trained on '{dataset.name}' yet. Run tune and train first.")
    years = dataset.split.evaluation_years
    contributions = pl.concat([year_contributions(dataset, year) for year in years])
    importance = importance_table(contributions)

    # 2. Write the report
    folder = registry.report_folder(dataset.name)
    folder.mkdir(parents=True, exist_ok=True)
    contributions.write_parquet(folder / "contributions.parquet")
    importance.write_parquet(folder / "importance.parquet")
    plots.save_chart(plots.importance_chart(importance), folder / "importance.png")
    return importance


def year_contributions(dataset, year):
    """Return the contributions of every input to the forecasts of one year, averaged over the seeds.

    Args:
        dataset: The `Dataset`.
        year: An evaluation year.

    Returns:
        A table with `origin`, `destination`, `year` and one column per input, with one row per
        scored row, in units of log(1 + flow).
    """
    # 1. The inputs of the scored rows, which are the same for every seed
    model_class = registry.get_model(MODEL)
    scored = dataset.scored_rows(year).select(datasets.CORRIDOR)  # [scored_rows, 2]
    rows = dataset.forecast_rows(model_class, year)  # [rows, columns]
    rows = rows.join(scored, on=datasets.CORRIDOR, how="semi", maintain_order="left")  # [scored_rows, columns]

    # 2. Average the contributions over the fitted models of all seeds
    per_seed = []
    for seed in training.seeds_of(model_class):
        model = model_class.load(training.fitted_model_path(dataset.name, MODEL, year, seed))
        per_seed.append(model.contributions(rows))  # [scored_rows, inputs]
    mean = np.mean([table.to_numpy() for table in per_seed], axis=0)  # [scored_rows, inputs]
    return rows.select(ROW_KEYS).hstack(pl.DataFrame(mean, schema=per_seed[0].columns, orient="row"))


def importance_table(contributions):
    """Return the mean absolute contribution of every input over all rows.

    Inputs that describe the same thing count together: the contributions of the past flows are added
    up in each row before the absolute value is taken. Every other input counts on its own.

    Args:
        contributions: The table of `year_contributions`, for one or more years.

    Returns:
        A table with `input` and `importance`, the largest importance first. All past flows are the
        input "past_flows".
    """
    long = contributions.unpivot(index=ROW_KEYS, variable_name="input", value_name="contribution")
    is_past_flow = pl.col("input").str.starts_with("scaled_previous_flow_")
    long = long.with_columns(pl.when(is_past_flow).then(pl.lit("past_flows")).otherwise("input").alias("input"))
    per_row = long.group_by(*ROW_KEYS, "input").agg(pl.col("contribution").sum())
    table = per_row.group_by("input").agg(pl.col("contribution").abs().mean().alias("importance"))
    return table.sort("importance", "input", descending=[True, False])
