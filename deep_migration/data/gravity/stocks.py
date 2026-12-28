"""Migrant stocks: how many people born in one country live in another one.

The OECD gives yearly numbers for the destinations it covers. The UN International Migrant Stock
gives every destination, but only for a few years. It fills the years before the OECD starts to
report a destination, and every year of the destinations the OECD never covers.
"""

import polars as pl

from deep_migration.data.gravity import sources, store

OECD_NAMES = {
    "BIRTH_COUNTRY": "origin",
    "REF_AREA": "destination",
    "TIME_PERIOD": "year",
    "OBS_VALUE": "migrant_stock",
}
# These columns mark the rows with the foreign-born population of both sexes.
OECD_TOTALS = {"MEASURE": "B14", "SEX": "_T", "BIRTH_PLACE": "_Z", "EDUCATION_LEV": "_Z"}
UN_CODE_NAMES = {"Location code of origin": "origin", "Location code of destination": "destination"}
# The year columns for both sexes. The columns for men and for women carry a suffix.
UN_YEARS = ["1990", "1995", "2000", "2005", "2010", "2015", "2020", "2024"]


def build():
    """Build the table of migrant stocks from the OECD and the UN file.

    A UN number is used only if its year is before the first year in which the OECD reports any
    country of birth for that destination. Gaps between the reported years are not filled.

    Returns:
        A table with `origin`, `destination`, `year`, `migrant_stock` (persons) and `source`, one
        row per pair and year with a reported number, sorted by year, origin and destination.
    """
    # 1. The OECD numbers
    oecd = _country_pairs(_read_oecd())

    # 2. The UN numbers of the years before the OECD starts, per destination
    first_oecd_years = oecd.group_by("destination").agg(first_oecd_year=pl.col("year").min())
    un = (
        _country_pairs(_read_un())
        .join(first_oecd_years, on="destination", how="left")
        .filter(pl.col("first_oecd_year").is_null() | (pl.col("year") < pl.col("first_oecd_year")))
        .drop("first_oecd_year")
    )

    # 3. One table
    stocks = pl.concat(
        [
            oecd.with_columns(source=pl.lit("OECD")),
            un.with_columns(source=pl.lit("UN International Migrant Stock 2024")),
        ]
    )
    return stocks.sort("year", "origin", "destination")


def _read_oecd():
    """Read the OECD stocks of the foreign-born population.

    Returns:
        A table with `origin`, `destination`, `year` and `migrant_stock`. It still has the codes
        that are not countries, and blank numbers stay empty.

    Raises:
        ValueError: If the file counts people in thousands or another unit.
    """
    raw = pl.read_csv(sources.raw_file("oecd_stock"), infer_schema=False)
    for column, total in OECD_TOTALS.items():
        if column in raw.columns:
            raw = raw.filter(pl.col(column) == total)
    if (raw["UNIT_MULT"] != "0").any():
        raise ValueError("The OECD stock file does not count in persons. Download it with persons as the unit.")
    return raw.rename(OECD_NAMES).select(
        pl.col("origin").replace("XKV", "XKX"),
        "destination",
        pl.col("year").cast(pl.Int32),
        pl.col("migrant_stock").cast(pl.Float64),
    )


def _read_un():
    """Read the UN stocks by destination and origin, both sexes together.

    Returns:
        A table with `origin`, `destination`, `year` and `migrant_stock`. The codes of regions
        and other groups are empty.
    """
    # 1. The sheet, all cells as text
    raw = pl.read_excel(
        sources.raw_file("un_stock"),
        sheet_name="Table 1",
        read_options={"header_row": 10},
        infer_schema_length=0,
    )

    # 2. One row per pair and year, with ISO3 codes instead of the numeric ones
    countries = pl.read_parquet(store.TABLES / "countries.parquet")
    return (
        raw.rename(UN_CODE_NAMES)
        .unpivot(on=UN_YEARS, index=["origin", "destination"], variable_name="year", value_name="migrant_stock")
        .select(
            pl.col("origin", "destination")
            .cast(pl.Int32)
            .replace_strict(countries["numeric_code"], countries["country"], default=None),
            pl.col("year").cast(pl.Int32),
            pl.col("migrant_stock").cast(pl.Float64),
        )
    )


def _country_pairs(stocks):
    """Keep the rows that have a number and join two different countries.

    Args:
        stocks: A table with `origin`, `destination` and `migrant_stock`.

    Returns:
        The kept rows of `stocks`.
    """
    countries = store.country_codes()
    return stocks.filter(
        pl.col("origin").is_in(countries)
        & pl.col("destination").is_in(countries)
        & (pl.col("origin") != pl.col("destination"))
        & pl.col("migrant_stock").is_not_null()
    )
