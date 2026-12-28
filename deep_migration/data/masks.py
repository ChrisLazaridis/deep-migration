"""The rules that decide which corridors and which rows count."""

import polars as pl


def active_corridors(flows, first_year, last_year):
    """Return the corridors with at least one reported flow above zero in the training years.

    Only these corridors are used in tuning, training and evaluation.

    Args:
        flows: Table with `origin`, `destination`, `year` and `flow`.
        first_year: First training year of the split.
        last_year: Last training year of the split.

    Returns:
        A sorted table with `origin` and `destination`.
    """
    in_training_years = pl.col("year").is_between(first_year, last_year)
    active = flows.filter(in_training_years, pl.col("flow") > 0)
    return active.select("origin", "destination").unique().sort("origin", "destination")


def is_reported_twice():
    """Return the condition that a flow was reported this year and the year before."""
    return pl.col("flow").is_not_null() & pl.col("previous_reported")
