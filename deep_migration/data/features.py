"""Joins the covariates a model asks for to its rows.

A row about year Y describes the period before it, from that period's first year up to Y-1. In yearly
data this is the year Y-1. Country covariates are summed up over these years by `PERIOD_RULES`, and
corridor covariates take the last known value up to Y-1. A gap is filled with the last known earlier
value. If there is none, it is filled with the median of that period over all countries or corridors
that have a value. A later value is never used.

A few covariates start later than the flows of some datasets. Before that they are empty, and an extra
column says from when on they are known.
"""

import polars as pl

from deep_migration.data import surroundings
from deep_migration.data.gravity import store

# How the years of a period become one value of a country covariate.
PERIOD_RULES = {
    # These states change slowly, so the value at the end of the period says where a country stands.
    "population": "last",
    "population_density": "last",
    "gdp": "last",
    "gdp_per_capita": "last",
    "labour_force": "last",
    "women_in_labour_force": "last",
    "urban_share": "last",
    "secondary_enrolment": "last",
    "life_expectancy": "last",
    "under5_mortality": "last",
    "share_christian": "last",
    "share_jewish": "last",
    "share_muslim": "last",
    "share_hindu": "last",
    "share_buddhist": "last",
    "share_not_religious": "last",
    # These swing or happen from year to year, so one year says little about the whole period.
    "unemployment": "average",
    "trade_share": "average",
    "foreign_investment": "average",
    "remittances_share": "average",
    "conflict_deaths": "average",
    "armed_conflict": "average",
    "war": "average",
    "temperature": "average",
    "precipitation": "average",
    "rainy_days": "average",
    "temperature_anomaly": "average",
    "precipitation_anomaly": "average",
    "rainy_days_anomaly": "average",
    # Growth rates in % add up by multiplying, so they become the yearly rate with the same total growth.
    "population_growth": "compound",
    "gdp_growth": "compound",
    "inflation": "compound",
}


def first_row_year(pair_features, country_features):
    """Return the first year that a row with these covariates can be about.

    Args:
        pair_features: Names of corridor covariates.
        country_features: Names of country covariates.

    Returns:
        The year after `store.FIRST_YEAR`, or 0 if none of the covariates changes over time.
    """
    changes = bool(country_features) or not set(pair_features) <= set(store.FIXED_PAIR_FEATURES)
    return store.FIRST_YEAR + 1 if changes else 0


def add_covariates(rows, pair_features, country_features, periods):
    """Add the covariates of the period before to every row.

    Args:
        rows: Table with `origin`, `destination` and `year`, sorted by year. Every year is in
            `periods`, after its first one, and not before `first_row_year` of the covariates.
        pair_features: Names of corridor covariates.
        country_features: Names of country covariates. Each is added for both sides, as
            `origin_<name>` and `destination_<name>`.
        periods: The first year of every period, increasing and without gaps between the periods.

    Returns:
        The rows in their original order, with the new columns. A covariate that starts after the
        period before the first row is empty until then. It comes with a column `<name>_known`, which
        is 0 in these rows and 1 in all others.

    Raises:
        ValueError: If a covariate is unknown.
    """
    known = {*store.FIXED_PAIR_FEATURES, *store.YEARLY_PAIR_FEATURES, *surroundings.PEOPLE_CLOSER_FEATURES}
    unknown = set(pair_features) - known
    if unknown:
        raise ValueError(f"Unknown pair features: {', '.join(sorted(unknown))}.")
    if country_features:
        rows = _add_country_features(rows, country_features, periods)
    for name in pair_features:
        if name in store.FIXED_PAIR_FEATURES:
            rows = _add_fixed_pair_feature(rows, name)
        elif name in surroundings.PEOPLE_CLOSER_FEATURES:
            rows = _add_people_closer(rows, name, periods)
        else:
            rows = _add_yearly_pair_feature(rows, name)
    yearly = [name for name in pair_features if name in store.YEARLY_PAIR_FEATURES]
    return _mark_late_covariates(rows, [*country_features, *yearly])


def _mark_late_covariates(rows, names):
    """Add the column `<name>_known` for every covariate that has no value yet in the first rows."""
    starts = {name: store.first_year(name) for name in names}
    first_row = rows["year"].min()
    return rows.with_columns(
        (pl.col("year") > start).cast(pl.Float64).alias(f"{name}_known")
        for name, start in starts.items()
        if start >= first_row
    )


def _periods_of(rows, periods):
    """Return the period starts from the period before the first row up to the last row."""
    return periods[periods.index(rows["year"].min()) - 1 : periods.index(rows["year"].max()) + 1]


def _add_country_features(rows, names, periods):
    """Add country covariates for the origin and the destination of every row."""
    table = complete_country_features(names, _periods_of(rows, periods))
    for side in ("origin", "destination"):
        renamed = table.rename({"country": side} | {name: f"{side}_{name}" for name in names})
        rows = rows.join(renamed, on=[side, "year"], how="left", maintain_order="left")
    return rows


def complete_country_features(names, years):
    """Return the covariates of all countries for the periods before the given years.

    Args:
        names: Names of country covariates.
        years: The first years of successive periods. Nothing from the last one on is read.

    Returns:
        A table sorted by year and country, with `country`, `year` and one column per name. It has a
        row per country and year of `years[1:]`, summed up from the calendar years since the year
        before it in `years`. Periods that end before the first value of all names have no rows, and
        a name that has no value yet is empty.

    Raises:
        ValueError: If a name is unknown.
        KeyError: If a name has no rule in `PERIOD_RULES`.
    """
    # 1. One row per country and calendar year, with the last known value of every covariate
    known = store.country_features(names).filter(pl.col("year") < years[-1])
    calendar = pl.DataFrame({"year": range(known["year"].min(), years[-1])}, schema={"year": pl.Int32})
    table = pl.DataFrame({"country": store.country_codes()}).join(calendar, how="cross")
    table = table.join(known, on=["country", "year"], how="left").sort("country", "year")
    filled = [pl.col(name).forward_fill().over("country").alias(f"filled_{name}") for name in names]
    table = table.with_columns(filled).filter(pl.col("year") >= years[0])

    # 2. Sum up the years of every period, for the row at the start of the next one
    starts = pl.Series(years, dtype=pl.Int32)
    table = table.with_columns(year=starts.gather(starts.search_sorted(table["year"], side="right")))
    table = table.group_by("country", "year").agg([_sum_up(name) for name in names])

    # 3. Countries without any value get the median of the others
    medians = [pl.col(name).fill_null(pl.col(name).median().over("year")) for name in names]
    return table.with_columns(medians).sort("year", "country")


def _sum_up(name):
    """Return the expression that turns the years of one period into one value, by `PERIOD_RULES`.

    With fewer than two known values in the period, it is the last known value up to its end.
    """
    last = pl.col(f"filled_{name}").last()
    rule = PERIOD_RULES[name]
    if rule == "last":
        return last.alias(name)
    values = pl.col(name)
    summary = values.mean() if rule == "average" else ((values / 100).log1p().mean().exp() - 1) * 100
    return pl.when(values.count() >= 2).then(summary).otherwise(last).alias(name)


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
    rows = rows.join_asof(table, on="year", by=["origin", "destination"], check_sortedness=False)
    if name == "migrant_stock":
        return rows.with_columns(pl.col(name).fill_null(0))
    medians = table.group_by("year").agg(pl.col(name).median().alias("median")).sort("year")
    return rows.join_asof(medians, on="year").with_columns(pl.col(name).fill_null(pl.col("median"))).drop("median")


def _add_people_closer(rows, name, periods):
    """Add the number of people who live closer to the origin than the destination does.

    They are counted with the population at the end of the period before.
    """
    populations = complete_country_features(["population"], _periods_of(rows, periods))
    table = surroundings.people_closer(name, populations)
    return rows.join(table, on=["origin", "destination", "year"], how="left", maintain_order="left")
