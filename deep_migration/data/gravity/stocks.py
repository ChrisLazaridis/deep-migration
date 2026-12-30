"""Migrant stocks: how many people born in one country live in another one.

The OECD gives yearly numbers for the destinations it covers. The UN International Migrant Stock
gives every destination, but only for a few years. It fills the years before the OECD starts to
report a destination, and every year of the destinations the OECD never covers. The World Bank Global
Bilateral Migration Database has nearly every pair, but only once per decade from 1960 to 2000. It fills
the years before the first number of a pair in the other two, and all its years if they have none.
"""

import zipfile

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
WORLD_BANK_NAMES = {"Country Origin Code": "origin", "Country Dest Code": "destination"}
WORLD_BANK_YEARS = {f"{year} [{year}]": str(year) for year in (1960, 1970, 1980, 1990, 2000)}
# The World Bank has one number for Serbia, Montenegro and Kosovo together.
SERBIA_AND_MONTENEGRO = "SCG"


def build():
    """Build the table of migrant stocks from the OECD, the UN and the World Bank file.

    A UN number is used only if its year is before the first year in which the OECD reports any
    country of birth for that destination. A World Bank number is used only if its year is before the
    first number of that pair in the other two. Gaps between the reported years are not filled.

    Returns:
        A table with `origin`, `destination`, `year`, `migrant_stock` (persons) and `source`, one
        row per pair and year with a reported number, sorted by year, origin and destination.
    """
    # 1. The OECD numbers, and those of the UN before the OECD starts, per destination
    oecd = _country_pairs(_read_oecd()).with_columns(source=pl.lit("OECD"))
    un = _country_pairs(_read_un()).with_columns(source=pl.lit("UN International Migrant Stock 2024"))
    stocks = _put_before(un, oecd, ["destination"])

    # 2. The World Bank numbers before the first of these, per pair
    world_bank = _country_pairs(_read_world_bank())
    world_bank = world_bank.with_columns(source=pl.lit("World Bank Global Bilateral Migration Database"))
    return _put_before(world_bank, stocks, ["origin", "destination"]).sort("year", "origin", "destination")


def _put_before(fallback, stocks, keys):
    """Add the numbers of another source from the years before `stocks` begins.

    Args:
        fallback: The table of the other source, with the columns of `stocks`.
        stocks: A table with `year` and the columns in `keys`.
        keys: The columns that say for what the first year is taken, such as each destination.

    Returns:
        The rows of `stocks`, and those of `fallback` from before the first year in `stocks` with the
        same keys. Where `stocks` has nothing for these keys, all rows of `fallback` are kept.
    """
    first_years = stocks.group_by(keys).agg(first_year=pl.col("year").min())
    earlier = fallback.join(first_years, on=keys, how="left")
    earlier = earlier.filter(pl.col("first_year").is_null() | (pl.col("year") < pl.col("first_year")))
    return pl.concat([stocks, earlier.drop("first_year")])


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


def _read_world_bank():
    """Read the World Bank stocks by origin and destination, both sexes together.

    Returns:
        A table with `origin`, `destination`, `year` and `migrant_stock`. It still has the codes that
        are not countries, and unknown numbers are empty.
    """
    # 1. The only file of the export, all cells as text. Its last lines are notes without codes
    with zipfile.ZipFile(sources.raw_file("world_bank_stock")) as archive:
        raw = pl.read_csv(archive.read(archive.namelist()[0]), infer_schema=False)  # [pairs * sexes, 11]
    raw = raw.filter(pl.col("Migration by Gender Code") == "TOT").rename(WORLD_BANK_NAMES | WORLD_BANK_YEARS)

    # 2. One row per pair and year. The export writes unknown numbers as ".."
    years = list(WORLD_BANK_YEARS.values())
    return raw.unpivot(
        on=years, index=["origin", "destination"], variable_name="year", value_name="migrant_stock"
    ).select(
        pl.col("origin", "destination").replace(SERBIA_AND_MONTENEGRO, "SRB"),
        pl.col("year").cast(pl.Int32),
        pl.col("migrant_stock").replace("..", None).cast(pl.Float64),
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
