"""Deaths in organised violence per country from the Uppsala Conflict Data Program (UCDP)."""

import zipfile

import polars as pl

from deep_migration.data.gravity import sources, state_numbers

# Best estimates of state-based, non-state and one-sided violence.
DEATH_COLUMNS = ["sb_total_deaths_best", "ns_total_deaths_best", "os_total_deaths_best"]


def build():
    """Build the deaths in organised violence per country and year.

    Returns:
        A table with `country`, `year` (Int32), `feature`, `value` (Float64) and `source`, sorted by
        country and year. The features are "conflict_deaths" (deaths in that year), "armed_conflict"
        (1 from 25 deaths on) and "war" (1 from 1,000 deaths on).
    """
    # 1. Read the only CSV file of the download, one row per state and year
    with zipfile.ZipFile(sources.raw_file("ucdp")) as archive:
        content = archive.read(archive.namelist()[0])
    states = pl.read_csv(content, columns=["country_id", "year", *DEATH_COLUMNS])  # [state_years, 5]

    # 2. Add up the three kinds of violence and the states of each country
    country = pl.col("country_id").replace_strict(state_numbers.GLEDITSCH_WARD, return_dtype=pl.String)
    deaths = pl.sum_horizontal(DEATH_COLUMNS).cast(pl.Float64)
    return (
        states.filter(~pl.col("country_id").is_in(state_numbers.LEFT_OUT))
        .group_by(country.alias("country"), pl.col("year").cast(pl.Int32))
        .agg(deaths.sum().alias("conflict_deaths"))  # [country_years, 3]
        .with_columns(
            (pl.col("conflict_deaths") >= 25).cast(pl.Float64).alias("armed_conflict"),
            (pl.col("conflict_deaths") >= 1000).cast(pl.Float64).alias("war"),
        )
        .unpivot(index=["country", "year"], variable_name="feature", value_name="value")  # [3 * country_years, 4]
        .with_columns(pl.lit("UCDP").alias("source"))
        .sort("country", "year", "feature")
    )
