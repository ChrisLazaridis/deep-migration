"""The command line: build a dataset, tune models, train models, compare them and explain one."""

import logging
import pathlib
import typing

import polars as pl
import torch
import typer

from deep_migration import registry
from deep_migration.data import builder
from deep_migration.data import dataset
from deep_migration.models import base
from deep_migration.models import training
from deep_migration.models import tuning
from deep_migration.reporting import comparison
from deep_migration.reporting import importance

app = typer.Typer(
    help="Forecast yearly migration between countries, and compare models.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)


def parse_years(text):
    """Turn "1995-2015" into (1995, 2015)."""
    first, separator, last = text.partition("-")
    if not (separator and first.isdigit() and last.isdigit()):
        raise typer.BadParameter(f"'{text}' is not a period. Write it like 1995-2015.")
    return int(first), int(last)


def parse_period_starts(text):
    """Turn "1960,1970,1980" into (1960, 1970, 1980)."""
    years = [year.strip() for year in text.split(",")]
    if not all(year.isdigit() for year in years):
        raise typer.BadParameter(f"'{text}' is not a list of years. Write it like 1960,1970,1980.")
    return tuple(int(year) for year in years)


DatasetName = typing.Annotated[str, typer.Option("--dataset", help="Name of a dataset made with build-dataset.")]
Device = typing.Annotated[
    str | None, typer.Option(help="Where to compute, such as cpu or cuda:0. Default: the GPU if there is one.")
]


# The metrics that `compare` prints. The saved tables have all of them.
PRINTED_METRICS = ("wape", "cpc", "r2", "log_rmse", "surge_f1", "decline_f1")


def _choose_device(device):
    """Return the requested device, or the GPU if there is one, or else the CPU."""
    if device is not None:
        return device
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _print_wide(table, text):
    """Print one line per model and one column per metric.

    Args:
        table: Table with `model`, `metric` and the numbers that `text` uses.
        text: Polars expression that writes the numbers of one cell.
    """
    cells = table.filter(pl.col("metric").is_in(PRINTED_METRICS)).select("model", "metric", text.alias("text"))
    wide = cells.pivot(on="metric", index="model", values="text").select("model", *PRINTED_METRICS)
    with pl.Config(
        tbl_rows=-1,
        tbl_cols=-1,
        tbl_width_chars=250,
        fmt_str_lengths=60,
        tbl_hide_dataframe_shape=True,
        tbl_hide_column_data_types=True,
    ):
        typer.echo(wide.fill_null("-"))


@app.callback()
def show_progress():
    """Show progress messages while a command runs."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")


@app.command()
def build_dataset(
    csv_path: typing.Annotated[
        pathlib.Path, typer.Argument(help="CSV with flows.", exists=True, dir_okay=False)
    ],
    name: typing.Annotated[str, typer.Option(help="Name of the new dataset.")],
    train: typing.Annotated[str, typer.Option(help="Training years, such as 1995-2015.")],
    validation: typing.Annotated[str, typer.Option(help="Years used for tuning, such as 2016-2018.")],
    evaluation: typing.Annotated[str, typer.Option(help="Years used for the comparison, such as 2019-2023.")],
    split_former_states: typing.Annotated[
        bool, typer.Option(help="Split migrants of former states over present countries, or leave them out.")
    ] = True,
    period_starts: typing.Annotated[
        str | None,
        typer.Option(help="First years of the periods, if a flow should cover several years, such as 1995,2000,2005."),
    ] = None,
):
    """Turn a CSV with flows into a dataset.

    The CSV has the columns origin, destination, year and inflow, or it is an OECD export or the file of Beyer et al.
    A CSV whose years are more than one year apart is read as periods: year is then the first year of a period,
    and inflow counts everyone who moved in the whole period.
    """
    starts = parse_period_starts(period_starts) if period_starts else ()
    split = dataset.YearSplit(parse_years(train), parse_years(validation), parse_years(evaluation), starts)
    new = builder.build_dataset(csv_path, name, split, split_former_states)
    typer.echo(f"Saved '{name}' in {registry.dataset_folder(name)}.")
    typer.echo(f"{len(new.countries)} countries, {len(new.flows)} rows, {len(new.mask)} active corridors.")
    without_covariates = builder.countries_without_covariates(new.countries)
    if without_covariates:
        typer.echo(f"No covariates for: {', '.join(without_covariates)}. They get the median of the others.")


@app.command()
def tune(
    dataset_name: DatasetName,
    model: typing.Annotated[
        str | None, typer.Option(help="A model with settings to choose. Default: all of them.")
    ] = None,
    device: Device = None,
):
    """Find the best settings of the tunable models on the validation years.

    An interrupted search continues where it stopped.
    """
    data = dataset.Dataset.load(dataset_name)
    tunable = [name for name, model_class in registry.models().items() if issubclass(model_class, base.Tunable)]
    for name in [model] if model else tunable:
        settings = tuning.Tuner(data, name, _choose_device(device)).tune()
        typer.echo(f"{name}: {settings}")


@app.command()
def train(
    dataset_name: DatasetName,
    model: typing.Annotated[str | None, typer.Option(help="Any model. Default: all of them.")] = None,
    device: Device = None,
):
    """Fit models for every evaluation year and save them.

    Models with settings to choose have to be tuned first.
    """
    data = dataset.Dataset.load(dataset_name)
    device = _choose_device(device)
    names = [model] if model else list(registry.models())
    for name in names:
        # Stops here, before any training, if a tunable model has not been tuned.
        training.create_model(name, dataset_name, device)
    for name in names:
        training.train(data, name, device)
        typer.echo(f"Trained {name}.")


@app.command()
def compare(
    dataset_name: DatasetName,
    model: typing.Annotated[str, typer.Option(help="The model that all others are compared with.")] = "persistence",
    device: Device = None,
):
    """Score all trained models on the evaluation years, and write tables and plots."""
    data = dataset.Dataset.load(dataset_name)
    result = comparison.compare(data, model, _choose_device(device))

    overall = result.metrics.filter(pl.col("scope") == "all")
    mean = pl.col("mean").round(3)
    with_spread = pl.format("{} ± {}", mean, pl.col("sd").round(3))  # empty for models with one seed
    typer.echo("All evaluation years, mean ± standard deviation over seeds:")
    _print_wide(overall, with_spread.fill_null(mean.cast(pl.String)))

    if len(result.differences):
        difference, lower, upper = (pl.col(name).round(3) for name in ("difference", "lower", "upper"))
        typer.echo(f"Difference from {model}, with 95% interval:")
        _print_wide(result.differences, pl.format("{} [{}, {}]", difference, lower, upper))
    if result.not_trained:
        typer.echo(f"Not trained yet: {', '.join(result.not_trained)}.")
    typer.echo(f"Tables and plots are in {registry.report_folder(dataset_name)}.")


@app.command()
def explain(dataset_name: DatasetName):
    """Show which inputs the trained boosted trees use for the evaluation years."""
    data = dataset.Dataset.load(dataset_name)
    importance.explain(data)
    typer.echo(f"The contributions, their summary and the chart are in {registry.report_folder(dataset_name)}.")
