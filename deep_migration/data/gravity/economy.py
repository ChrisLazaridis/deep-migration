"""Yearly economy and demography covariates of all countries, from 1960 to 2025.

The World Bank's World Development Indicators come first. Where they have no value for a country and
year, a fallback fills in: UN World Population Prospects or the Penn World Table, as named in
`FEATURES`, or another World Bank series, as named in `STAND_INS`. A fallback on another level is scaled
to meet the first series in the nearest year that both have, so that a change of source never looks like
a change in the country.
"""

import zipfile

import polars as pl

from deep_migration.data.gravity import sources, store

FIRST_YEAR = 1960
LAST_YEAR = 2025

# GDP is in constant US$ of this year.
PRICE_YEAR = 2015

WORLD_BANK = "World Bank"
UN = "UN World Population Prospects"
PWT = "Penn World Table"

# feature: (World Bank indicator, fallback source, column of the fallback)
# GDP and GDP per capita are in constant 2015 US$, shares and growth rates in percent.
FEATURES = {
    "population": ("SP.POP.TOTL", UN, "TPopulation1July"),
    "gdp": ("NY.GDP.MKTP.KD", PWT, "gdp"),
    "gdp_per_capita": ("NY.GDP.PCAP.KD", PWT, "gdp_per_capita"),
    "gdp_growth": ("NY.GDP.MKTP.KD.ZG", PWT, "gdp_growth"),
    "inflation": ("FP.CPI.TOTL.ZG", None, None),
    "trade_share": ("NE.TRD.GNFS.ZS", None, None),
    "foreign_investment": ("BX.KLT.DINV.WD.GD.ZS", None, None),
    "remittances_share": ("BX.TRF.PWKR.DT.GD.ZS", None, None),
    "unemployment": ("SL.UEM.TOTL.ZS", None, None),
    "labour_force": ("SL.TLF.TOTL.IN", None, None),
    "women_in_labour_force": ("SL.TLF.TOTL.FE.ZS", None, None),
    "urban_share": ("SP.URB.TOTL.IN.ZS", None, None),
    "secondary_enrolment": ("SE.SEC.ENRR", None, None),
    "life_expectancy": ("SP.DYN.LE00.IN", UN, "LEx"),
    "under5_mortality": ("SH.DYN.MORT", UN, "Q5"),
    "population_density": ("EN.POP.DNST", UN, "PopDensity"),
    "population_growth": ("SP.POP.GROW", UN, "PopGrowthRate"),
}

# Growth rates have no level to scale.
GROWTH_RATES = ("population_growth", "gdp_growth")

# Labour force: the share of all people from 15 on who work or look for work, times their number.
WORKERS = pl.col("SL.TLF.CACT.NE.ZS") / 100 * (pl.col("SP.POP.1564.TO") + pl.col("SP.POP.65UP.TO"))
WOMEN = pl.col("SL.TLF.CACT.FE.NE.ZS") / 100 * (pl.col("SP.POP.1564.FE.IN") + pl.col("SP.POP.65UP.FE.IN"))
MEN = pl.col("SL.TLF.CACT.MA.NE.ZS") / 100 * (pl.col("SP.POP.1564.MA.IN") + pl.col("SP.POP.65UP.MA.IN"))
# Exports and imports of goods and services. Both sums are in the US$ of the year, and so is this GDP.
TRADE = pl.col("BX.GSR.GNFS.CD") + pl.col("BM.GSR.GNFS.CD")
CURRENT_GDP = pl.col("NY.GDP.MKTP.CD")
GOODS_TRADE = pl.col("TG.VAL.TOTL.GD.ZS")
BALANCE = 100 * TRADE / CURRENT_GDP

# Trade in goods and services is 1 to 2.3 times trade in goods alone in nearly all countries. Outside
# these limits one of the two sources is wrong, such as the balance of payments of Liberia up to 1987.
LEAST_TRADE, MOST_TRADE = 0.5, 3
TOO_LITTLE = (BALANCE < LEAST_TRADE * GOODS_TRADE).fill_null(False)

# Other World Bank series that measure nearly the same, as source: {feature: value}. They need no scaling.
STAND_INS = {
    "World Bank, national estimates": {
        "unemployment": pl.col("SL.UEM.TOTL.NE.ZS"),
        "labour_force": WORKERS,
        "women_in_labour_force": 100 * WOMEN / (WOMEN + MEN),
    },
    "World Bank, balance of payments": {"trade_share": pl.when(~TOO_LITTLE).then(BALANCE)},
    "World Bank, GDP deflator": {"inflation": pl.col("NY.GDP.DEFL.KD.ZG")},
}

# Trade in goods alone is less than trade in goods and services, so this one is scaled.
GOODS_ONLY = "World Bank, trade in goods"


def build():
    """Build the economy and demography covariates from the raw files.

    Returns:
        A table with `country` (ISO3), `year` (Int32), `feature`, `value` (Float64) and `source`,
        one row per available value, sorted by feature, country and year.
    """
    indicators = read_indicators()  # [countries * years, 2 + indicators]
    world_bank = pick(indicators, {name: pl.col(code) for name, (code, _, _) in FEATURES.items()}, WORLD_BANK)
    stand_ins = [pick(indicators, values, source) for source, values in STAND_INS.items()]
    goods = pick(indicators, {"trade_share": GOODS_TRADE}, GOODS_ONLY)
    un = link(read_un_population(), world_bank)  # [values, 5]
    population = first_available([world_bank, un]).filter(pl.col("feature") == "population")
    penn = link(penn_world_table_values(population), world_bank)  # [values, 5]
    same_level = first_available([world_bank, un, penn, *stand_ins])  # [values, 5]
    trade = (
        link(goods, same_level)
        .join(goods.select("country", "year", goods="value"), on=["country", "year"])
        .filter((pl.col("value") / pl.col("goods")).is_between(LEAST_TRADE, MOST_TRADE))
        .drop("goods")  # [values, 5]
    )
    return (
        first_available([same_level, trade])
        .filter(
            pl.col("country").is_in(store.country_codes()),
            pl.col("year").is_between(FIRST_YEAR, LAST_YEAR),
        )
        .sort("feature", "country", "year")  # [values, 5]
    )


def first_available(tables):
    """Combine tables of values, where an earlier table wins over a later one.

    Args:
        tables: Tables with `country`, `year`, `feature`, `value` and `source`, best source first.

    Returns:
        A table with the same columns and one row per country, year and feature.
    """
    return pl.concat(tables).unique(["country", "year", "feature"], keep="first", maintain_order=True)


def read_indicators():
    """Read all World Bank indicators that are used.

    Returns:
        A table with `country`, `year` and one column per indicator, named by its code. It still
        contains the World Bank's regions and income groups.
    """
    expressions = [GOODS_TRADE, *(value for values in STAND_INS.values() for value in values.values())]
    codes = {code for code, _, _ in FEATURES.values()}
    codes.update(code for expression in expressions for code in expression.meta.root_names())
    years = [str(year) for year in range(FIRST_YEAR, LAST_YEAR + 1)]
    with zipfile.ZipFile(sources.raw_file("world_bank")) as archive:
        table = pl.read_csv(
            archive.read("WDICSV.csv"),
            columns=["Country Code", "Indicator Code", *years],
            schema_overrides=dict.fromkeys(years, pl.Float64),
        )  # [countries * indicators, 2 + years]
    return (
        table.filter(pl.col("Indicator Code").is_in(codes))
        .unpivot(index=["Country Code", "Indicator Code"], variable_name="year", value_name="value")
        .pivot(on="Indicator Code", index=["Country Code", "year"], values="value")
        .rename({"Country Code": "country"})
        .with_columns(pl.col("year").cast(pl.Int32))  # [countries * years, 2 + indicators]
    )


def pick(indicators, values, source):
    """Compute features from World Bank indicators.

    Args:
        indicators: The table of `read_indicators`.
        values: A dictionary from feature name to the expression that gives its value.
        source: Name of the source of all values.

    Returns:
        A table with `country`, `year`, `feature`, `value` and `source`.
    """
    return to_values(indicators.select("country", "year", **values), source)


def fallback_columns(source):
    """Return which column of a fallback source fills which feature.

    Args:
        source: Name of the fallback source, as used in `FEATURES`.

    Returns:
        A dictionary from column name to feature name.
    """
    return {column: feature for feature, (_, fallback, column) in FEATURES.items() if fallback == source}


def to_values(table, source):
    """Turn one column per feature into one row per available value.

    Args:
        table: A table with `country`, `year` and one column per feature.
        source: Name of the source of all values.

    Returns:
        A table with `country`, `year`, `feature`, `value` and `source`.
    """
    return (
        table.unpivot(index=["country", "year"], variable_name="feature", value_name="value")
        .drop_nulls("value")
        .with_columns(source=pl.lit(source))  # [values, 5]
    )


def read_un_population():
    """Read the estimates and medium projections of UN World Population Prospects.

    Returns:
        A table with `country`, `year`, `feature`, `value` and `source`.
    """
    columns = fallback_columns(UN)
    table = pl.read_csv(
        sources.raw_file("un_population"),
        columns=["ISO3_code", "Time", *columns],
        schema_overrides=dict.fromkeys(columns, pl.Float64),
    )  # [locations * years, 2 + features]
    table = (
        table.filter(pl.col("ISO3_code").is_not_null())  # the other rows are regions and groups
        .rename({"ISO3_code": "country", "Time": "year", **columns})
        .with_columns(
            pl.col("year").cast(pl.Int32),
            pl.col("population") * 1000,  # the file counts in thousands
        )  # [countries * years, 2 + features]
    )
    return to_values(table, UN)


def penn_world_table_values(population):
    """Return GDP and GDP per capita in constant 2015 US$, and GDP growth in %, from the Penn World Table.

    The table's real GDP (`rgdpna`) gives the change over time. Its GDP of 2015 in current US$
    (`cgdpo` times the price level `pl_gdpo`) gives the level.

    Args:
        population: Population values with `country`, `year` and `value`.

    Returns:
        A table with `country`, `year`, `feature`, `value` and `source`.
    """
    penn = pl.read_excel(
        sources.raw_file("penn_world_table"),
        sheet_name="Data",
        columns=["countrycode", "year", "rgdpna", "cgdpo", "pl_gdpo"],
    ).with_columns(pl.col("year").cast(pl.Int32))  # [countries * years, 5]
    before = penn.select("countrycode", pl.col("year") + 1, before="rgdpna")  # [countries * years, 3]
    price_year = penn.filter(pl.col("year") == PRICE_YEAR).select(
        "countrycode", level=pl.col("cgdpo") * pl.col("pl_gdpo") * 1e6 / pl.col("rgdpna")
    )  # [countries, 2]
    table = (
        penn.join(price_year, on="countrycode")
        .join(before, on=["countrycode", "year"], how="left")
        .select(
            country="countrycode",
            year="year",
            gdp=pl.col("rgdpna") * pl.col("level"),
            gdp_growth=(pl.col("rgdpna") / pl.col("before") - 1) * 100,
        )
        .join(population, on=["country", "year"], how="left")
        .select("country", "year", "gdp", "gdp_growth", gdp_per_capita=pl.col("gdp") / pl.col("value"))
    )  # [countries * years, 5]
    return to_values(table, PWT)


def link(fallback, first):
    """Scale fallback values so that they continue a better series without a jump.

    Each value is multiplied by the ratio of the two sources in the nearest year that both have. It
    stays as it is for countries the better series does not cover, and for growth rates.

    Args:
        fallback: Values with `country`, `year`, `feature`, `value` and `source`.
        first: The values of the better series, with the same columns.

    Returns:
        The fallback table with scaled values.
    """
    ratios = (
        fallback.join(first, on=["country", "year", "feature"], suffix="_first")
        .filter(~pl.col("feature").is_in(GROWTH_RATES))
        .select("country", "year", "feature", ratio=pl.col("value_first") / pl.col("value"))
        .sort("year")
    )  # [values that both have, 4]
    linked = fallback.sort("year").join_asof(
        ratios, on="year", by=["country", "feature"], strategy="nearest", check_sortedness=False
    )  # [values, 6]
    return linked.select("country", "year", "feature", pl.col("value") * pl.col("ratio").fill_null(1), "source")
