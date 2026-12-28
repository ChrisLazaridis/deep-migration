"""The rules that decide which corridors and which rows count."""

import polars as pl

# Destinations that are forecast but not scored.
NOT_SCORED = ("COL", "CRI", "EST", "ISR", "LTU", "LVA", "SVN")


def first_active_years(flows):
    """Return the first year with a reported flow above zero for every corridor.

    Corridors that never had one are left out.

    Args:
        flows: Table with `origin`, `destination`, `year` and `flow`.

    Returns:
        A table with `origin`, `destination` and `first_active_year`.
    """
    return (
        flows.filter(pl.col("flow") > 0)
        .group_by("origin", "destination")
        .agg(pl.col("year").min().alias("first_active_year"))
        .sort("origin", "destination")
    )


def is_active(forecast_year):
    """Return the condition that a corridor was active before the forecast year."""
    return pl.col("first_active_year") < forecast_year


def is_reported_twice():
    """Return the condition that a flow was reported this year and the year before."""
    return pl.col("flow").is_not_null() & pl.col("previous_reported")
