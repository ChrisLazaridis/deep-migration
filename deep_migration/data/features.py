"""Joins the covariates a model asks for to its rows.

A row about year Y gets the covariates of year Y-1. A gap is filled with the last known earlier value.
If there is none, it is filled with the median of that year over all countries or corridors that have
a value. A later value is never used.
"""

import polars as pl

from deep_migration.data import surroundings
from deep_migration.data.gravity import store


def add_covariates(rows, pair_features, country_features):
    """Add the covariates of the year before to every row.

    Args:
        rows: Table with `origin`, `destination` and `year`, sorted by year.
        pair_features: Names of corridor covariates.
        country_features: Names of country covariates. Each is added for both sides, as
            `origin_<name>` and `destination_<name>`.

    Returns:
        The rows in their original order, with the new columns.
    """
    known = {*store.FIXED_PAIR_FEATURES, *store.YEARLY_PAIR_FEATURES, *surroundings.PEOPLE_CLOSER_FEATURES}
    unknown = set(pair_features) - known
    if unknown:
        raise ValueError(f"Unknown pair features: {', '.join(sorted(unknown))}.")
    if country_features:
        rows = _add_country_features(rows, country_features)
    for name in pair_features:
        if name in store.FIXED_PAIR_FEATURES:
            rows = _add_fixed_pair_feature(rows, name)
        elif name in surroundings.PEOPLE_CLOSER_FEATURES:
            rows = _add_people_closer(rows, name)
        else:
            rows = _add_yearly_pair_feature(rows, name)
    return rows


def _add_country_features(rows, names):
    """Add country covariates for the origin and the destination of every row."""
    first_year = rows["year"].min() - 1
    last_year = rows["year"].max() - 1
    table = complete_country_features(names, first_year, last_year)
    table = table.with_columns(pl.col("year") + 1)
    for side in ("origin", "destination"):
        renamed = table.rename({"country": side} | {name: f"{side}_{name}" for name in names})
        rows = rows.join(renamed, on=[side, "year"], how="left", maintain_order="left")
    return rows


def complete_country_features(names, first_year, last_year):
    """Return the covariates of all countries without gaps.

    Args:
        names: Names of country covariates.
        first_year: First year to return.
        last_year: Last year to return. Nothing later is read.

    Returns:
        A table with one row per country and year, and one column per name.
    """
    known = store.country_features(names).filter(pl.col("year") <= last_year)
    all_years = pl.DataFrame({"year": range(known["year"].min(), last_year + 1)}, schema={"year": pl.Int32})
    grid = pl.DataFrame({"country": store.country_codes()}).join(all_years, how="cross")
    table = grid.join(known, on=["country", "year"], how="left").sort("country", "year")

    table = table.with_columns(pl.col(names).forward_fill().over("country"))
    table = table.filter(pl.col("year") >= first_year)
    medians = [pl.col(name).fill_null(pl.col(name).median().over("year")) for name in names]
    table = table.with_columns(medians).sort("year", "country")

    empty = [name for name in names if table[name].null_count()]
    if empty:
        raise ValueError(f"These covariates do not reach back to {first_year}: {', '.join(empty)}.")
    return table


def _add_fixed_pair_feature(rows, name):
    """Add a corridor covariate that never changes. A gap becomes the median over all corridors."""
    table = store.fixed_pair_feature(name)
    rows = rows.join(table, on=["origin", "destination"], how="left", maintain_order="left")
    return rows.with_columns(pl.col(name).fill_null(table[name].median()))


def _add_yearly_pair_feature(rows, name):
    """Add the last known value of a corridor covariate, up to the year before.

    A corridor without one gets the median of the last year with data. Migrant stock is 0 instead.
    """
    table = store.yearly_pair_feature(name).with_columns(pl.col("year") + 1).sort("year")
    if rows["year"].min() < table["year"].min():
        raise ValueError(f"These covariates do not reach back to {rows['year'].min() - 1}: {name}.")
    rows = rows.join_asof(table, on="year", by=["origin", "destination"], check_sortedness=False)
    if name == "migrant_stock":
        return rows.with_columns(pl.col(name).fill_null(0))
    medians = table.group_by("year").agg(pl.col(name).median().alias("median")).sort("year")
    return rows.join_asof(medians, on="year").with_columns(pl.col(name).fill_null(pl.col("median"))).drop("median")


def _add_people_closer(rows, name):
    """Add the number of people who live closer to the origin than the destination does."""
    populations = complete_country_features(["population"], rows["year"].min() - 1, rows["year"].max() - 1)
    table = surroundings.people_closer(name, populations).with_columns(pl.col("year") + 1)
    return rows.join(table, on=["origin", "destination", "year"], how="left", maintain_order="left")
