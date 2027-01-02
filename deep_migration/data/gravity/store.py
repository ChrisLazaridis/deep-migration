"""Reads the committed covariate tables.

Every table holds one value per row together with its source. Missing values are simply not there.
"""

import functools
import importlib.resources

import polars as pl

TABLES = importlib.resources.files("deep_migration.data.gravity") / "tables"

# The first year with covariates that change over time. Religion is older, and a few start later.
FIRST_YEAR = 1960

# Covariates that describe a corridor and never change.
FIXED_PAIR_FEATURES = (
    "distance_km",
    "shares_border",
    "common_official_language",
    "common_spoken_language",
    "colonial_tie",
)

# Covariates that describe a corridor in one year. Each has its own table.
YEARLY_PAIR_FEATURES = ("visa_needed", "migrant_stock")


@functools.cache
def _read(table_name):
    """Read one table and keep it in memory."""
    return pl.read_parquet(TABLES / f"{table_name}.parquet")


def country_codes():
    """Return the ISO3 codes of all countries and territories, in alphabetical order."""
    return _read("countries")["country"].sort().to_list()


def covered_years():
    """Return the first and the last year with country covariates."""
    years = _read("country_year")["year"]
    return years.min(), years.max()


def first_year(name):
    """Return the first year with values of a country covariate or of a yearly corridor covariate.

    Args:
        name: Name of the covariate.

    Returns:
        The year, as an int.

    Raises:
        ValueError: If `name` is not in `YEARLY_PAIR_FEATURES` and is not a country covariate.
    """
    table = yearly_pair_feature(name) if name in YEARLY_PAIR_FEATURES else country_features([name])
    return table["year"].min()


def country_features(names):
    """Return country covariates in one column each.

    Args:
        names: Names of country covariates.

    Returns:
        A table with `country`, `year` and one column per name.
    """
    values = _read("country_year")
    unknown = set(names) - set(values["feature"].unique())
    if unknown:
        raise ValueError(f"Unknown country features: {', '.join(sorted(unknown))}.")
    return (
        values.filter(pl.col("feature").is_in(list(names)))
        .pivot(on="feature", index=["country", "year"], values="value")
        .select("country", "year", *names)
    )


def fixed_pair_feature(name):
    """Return `origin`, `destination` and one covariate that never changes."""
    return _read("pairs").select("origin", "destination", name)


def yearly_pair_feature(name):
    """Return `origin`, `destination`, `year` and one covariate that changes over time."""
    return _read(name).select("origin", "destination", "year", name)
