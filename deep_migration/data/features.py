"""Joins the covariates a model asks for to its rows.

A row about year Y always gets the covariates of year Y-1.
"""

import polars as pl

from deep_migration.data.gravity import store


def add_covariates(rows, pair_features, country_features, countries):
    """Add the covariates of the year before to every row.

    Args:
        rows: Table with `origin`, `destination` and `year`.
        pair_features: Names of corridor covariates.
        country_features: Names of country covariates. Each is added for both sides, as
            `origin_<name>` and `destination_<name>`.
        countries: All countries of the dataset. Gaps are filled with the median over them.

    Returns:
        The rows in their original order, with the new columns.
    """
    unknown = set(pair_features) - set(store.FIXED_PAIR_FEATURES) - set(store.YEARLY_PAIR_FEATURES)
    if unknown:
        raise ValueError(f"Unknown pair features: {', '.join(sorted(unknown))}.")
    if country_features:
        rows = _add_country_features(rows, country_features, countries)

    fixed = [name for name in pair_features if name in store.FIXED_PAIR_FEATURES]
    if fixed:
        table = store.fixed_pair_features(fixed)
        rows = rows.join(table, on=["origin", "destination"], how="left", maintain_order="left")
    for name in pair_features:
        if name in store.YEARLY_PAIR_FEATURES:
            table = store.yearly_pair_feature(name).with_columns(pl.col("year") + 1)
            keys = ["origin", "destination", "year"]
            rows = rows.join(table, on=keys, how="left", maintain_order="left")
    return rows.with_columns(pl.col(pair_features).fill_null(0))


def _add_country_features(rows, names, countries):
    """Add country covariates for the origin and the destination of every row."""
    first_year = rows["year"].min() - 1
    last_year = rows["year"].max() - 1
    table = complete_country_features(names, countries, first_year, last_year)
    table = table.with_columns(pl.col("year") + 1)
    for side in ("origin", "destination"):
        renamed = table.rename({"country": side} | {name: f"{side}_{name}" for name in names})
        rows = rows.join(renamed, on=[side, "year"], how="left", maintain_order="left")
    return rows


def complete_country_features(names, countries, first_year, last_year):
    """Return country covariates without gaps.

    A missing value becomes the median over the countries of the dataset in the same year.

    Returns:
        A table with one row per country and year, and one column per name.
    """
    years = pl.DataFrame({"year": range(first_year, last_year + 1)}, schema={"year": pl.Int32})
    grid = pl.DataFrame({"country": countries}).join(years, how="cross")
    table = grid.join(store.country_features(names), on=["country", "year"], how="left")
    medians = [pl.col(name).fill_null(pl.col(name).median().over("year")) for name in names]
    return table.with_columns(medians).sort("year", "country")
