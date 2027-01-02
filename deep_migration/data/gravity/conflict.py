"""Deaths in conflicts per country, from the Uppsala Conflict Data Program (UCDP) and PRIO in Oslo.

Since 1989 UCDP counts all deaths in organised violence within every country. For the years before, the
UCDP/PRIO list of armed conflicts says which countries had one, and PRIO how many people died in it.
The list only has conflicts with a government on at least one side, so violence between other groups
and attacks on civilians are missing before 1989.
"""

import zipfile

import polars as pl

from deep_migration.data.gravity import sources, state_numbers, store

# Best estimates of state-based, non-state and one-sided violence.
DEATH_COLUMNS = ["sb_total_deaths_best", "ns_total_deaths_best", "os_total_deaths_best"]


def build():
    """Build the deaths in conflicts per country and year.

    Returns:
        A table with `country`, `year` (Int32), `feature`, `value` (Float64) and `source`, sorted by
        country and year. The features are "conflict_deaths" (deaths in that year), "armed_conflict"
        (1 from 25 deaths on) and "war" (1 from 1,000 deaths on). Before 1989 the list decides whether
        a conflict reached these limits, not the estimated deaths.
    """
    counted = _counted_deaths()  # [country_years, 6]
    listed = _listed_conflicts(range(store.FIRST_YEAR, counted["year"].min()))  # [country_years, 6]
    return (
        pl.concat([listed, counted])
        .unpivot(index=["country", "year", "source"], variable_name="feature", value_name="value")
        .select("country", "year", "feature", "value", "source")
        .sort("country", "year", "feature")
    )


def _read_zipped_csv(name, columns):
    """Read some columns of the only CSV file in a download.

    Args:
        name: Name of the source.
        columns: The columns to read, with their types.
    """
    with zipfile.ZipFile(sources.raw_file(name)) as archive:
        content = archive.read(archive.namelist()[0])
    return pl.read_csv(content, columns=list(columns), schema_overrides=columns)


def _counted_deaths():
    """Return the three features for the years in which UCDP counts the deaths within every country.

    Returns:
        A table with `country`, `year`, `conflict_deaths`, `armed_conflict`, `war` and `source`.
    """
    types = {"country_id": pl.Int64, "year": pl.Int32} | dict.fromkeys(DEATH_COLUMNS, pl.Float64)
    states = _read_zipped_csv("ucdp", types)  # [state_years, 5]
    country = pl.col("country_id").replace_strict(state_numbers.GLEDITSCH_WARD, return_dtype=pl.String)
    return (
        states.filter(~pl.col("country_id").is_in(state_numbers.LEFT_OUT))
        .group_by(country.alias("country"), "year")
        .agg(pl.sum_horizontal(DEATH_COLUMNS).sum().alias("conflict_deaths"))  # [country_years, 3]
        .with_columns(
            (pl.col("conflict_deaths") >= 25).cast(pl.Float64).alias("armed_conflict"),
            (pl.col("conflict_deaths") >= 1000).cast(pl.Float64).alias("war"),
            pl.lit("UCDP").alias("source"),
        )
    )


def _listed_conflicts(years):
    """Return the three features for earlier years, from the list of armed conflicts.

    The list decides where there was a conflict. A conflict without a number of deaths gets the lowest
    number that its listed intensity allows. A country that is not listed had no conflict.

    Args:
        years: The years to return.

    Returns:
        The same columns as `_counted_deaths`, with a row for every country and year.
    """
    # 1. The countries in conflict. Intensity 2 means at least 1,000 deaths in the year.
    types = {"gwno_loc": pl.String, "year": pl.Int32, "intensity_level": pl.Int64}
    conflicts = _read_zipped_csv("ucdp_prio", types).rename({"gwno_loc": "places"})  # [conflict_years, 3]
    conflicts = _one_row_per_country(conflicts, years).group_by("country", "year").agg(
        pl.lit(1.0).alias("armed_conflict"), (pl.col("intensity_level") == 2).any().cast(pl.Float64).alias("war")
    )
    lowest = pl.when(pl.col("war") == 1).then(1000.0).otherwise(25.0)
    conflicts = conflicts.join(_battle_deaths(years), on=["country", "year"], how="left")
    conflicts = conflicts.with_columns(pl.col("conflict_deaths").fill_null(lowest))  # [country_years, 5]

    # 2. All other countries and years
    countries = set(state_numbers.GLEDITSCH_WARD.values())
    table = pl.DataFrame({"country": sorted(countries)}).join(
        pl.DataFrame({"year": years}, schema={"year": pl.Int32}), how="cross"
    )
    features = ["conflict_deaths", "armed_conflict", "war"]
    table = table.join(conflicts, on=["country", "year"], how="left").with_columns(pl.col(features).fill_null(0))
    return table.select("country", "year", *features, pl.lit("UCDP/PRIO").alias("source"))


def _battle_deaths(years):
    """Return the battle deaths per country and year that PRIO estimates.

    Without a best estimate it is the geometric mean of the lowest and the highest one. The deaths in a
    war between states are split equally over them, because nobody recorded where they happened.

    Args:
        years: The years to return.

    Returns:
        A table with `country`, `year` and `conflict_deaths`, for the countries with a conflict.
    """
    types = {"gwnoloc": pl.String, "year": pl.Int32}
    types |= dict.fromkeys(["bdeadlow", "bdeadhig", "bdeadbes"], pl.Float64)
    conflicts = pl.read_excel(
        sources.raw_file("prio_battle_deaths"), columns=list(types), schema_overrides=types
    ).rename({"gwnoloc": "places"})  # [conflict_years, 5]
    between = (pl.col("bdeadlow") * pl.col("bdeadhig")).sqrt()
    deaths = pl.when(pl.col("bdeadbes") >= 0).then("bdeadbes").otherwise(between) / pl.col("number_of_places")
    return (
        _one_row_per_country(conflicts, years)
        .group_by("country", "year")
        .agg(deaths.sum().alias("conflict_deaths"))  # [country_years, 3]
    )


def _one_row_per_country(conflicts, years):
    """Repeat every conflict for each country it is listed under.

    Args:
        conflicts: Table with `year` and `places`, the state numbers separated by commas.
        years: The years to keep.

    Returns:
        The table with `country` and `number_of_places` instead of `places`.
    """
    places = pl.col("places").str.split(",")
    number = pl.col("places").str.strip_chars().cast(pl.Int64)
    return (
        conflicts.filter(pl.col("year").is_in(years))
        .with_columns(places, places.list.len().alias("number_of_places"))
        .explode("places")
        .with_columns(number)
        .filter(~pl.col("places").is_in(state_numbers.LEFT_OUT))
        .with_columns(pl.col("places").replace_strict(state_numbers.GLEDITSCH_WARD, return_dtype=pl.String))
        .rename({"places": "country"})
    )
