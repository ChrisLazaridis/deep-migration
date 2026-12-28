"""Religious make-up of each country from the World Religion Project, which reports every five years."""

import polars as pl

from deep_migration.data.gravity import sources, state_numbers

FIRST_YEAR = 1960

# Feature name and the column with its number of followers. Shares are of these six groups together.
GROUPS = {
    "share_christian": "chrstgen",
    "share_jewish": "judgen",
    "share_muslim": "islmgen",
    "share_hindu": "hindgen",
    "share_buddhist": "budgen",
    "share_not_religious": "nonrelig",
}

# West Germany and North and South Yemen are still listed in 1990, next to the united countries.
COUNTED_TWICE_IN_1990 = (260, 678, 680)


def build():
    """Build the share of each religious group per country and year.

    Returns:
        A table with `country`, `year` (Int32), `feature`, `value` (Float64, 0 to 1) and `source`,
        sorted by feature, country and year. It only has the years the project reports.
    """
    # 1. Read the followers of each group, one row per state and year
    path = sources.raw_file("world_religion_project")
    states = pl.read_csv(path, columns=["year", "state", *GROUPS.values()])  # [state_years, 8]

    # 2. Add up the states of each country
    counted_twice = (pl.col("year") == 1990) & pl.col("state").is_in(COUNTED_TWICE_IN_1990)
    left_out = pl.col("state").is_in(state_numbers.LEFT_OUT)
    country = pl.col("state").replace_strict(state_numbers.CORRELATES_OF_WAR, return_dtype=pl.String)
    countries = (
        states.filter(pl.col("year") >= FIRST_YEAR, ~counted_twice, ~left_out)
        .group_by(country.alias("country"), pl.col("year").cast(pl.Int32))
        .agg(pl.col(column).sum().alias(feature) for feature, column in GROUPS.items())
    )  # [country_years, 8]

    # 3. Turn the followers into shares, one row per feature
    return (
        countries.with_columns(pl.col(list(GROUPS)) / pl.sum_horizontal(list(GROUPS)))
        .unpivot(index=["country", "year"], variable_name="feature", value_name="value")
        .with_columns(source=pl.lit("World Religion Project"))  # [country_years * 6, 5]
        .sort("feature", "country", "year")
    )
