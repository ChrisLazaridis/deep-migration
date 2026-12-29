"""Yearly temperature, precipitation and rainy days of all countries, from 1960 to 2025.

Country averages come from CRU CY of the Climatic Research Unit, University of East Anglia. Countries that it
does not have get temperature and precipitation from the World Bank Climate Change Knowledge Portal, which
serves CRU TS 4.07 up to 2022 and has no rainy days.

Each of the three has an anomaly that tells how unusual the year was: the value minus the mean of the 30 years
before, divided by their standard deviation. The year itself is not part of the 30 years.
"""

import json

import polars as pl

from deep_migration.data.gravity import sources, store

FIRST_YEAR = 1960
LAST_YEAR = 2025

# The years before a year that its anomaly compares it with.
NORMAL_YEARS = 30

CRU = "CRU CY 4.10"
PORTAL = "World Bank Climate Change Knowledge Portal"

# feature: (CRU variable, portal variable). The units are degrees Celsius, mm per year and days per year.
# A rainy day has at least 0.1 mm of precipitation.
FEATURES = {
    "temperature": ("tmp", "tas"),
    "precipitation": ("pre", "pr"),
    "rainy_days": ("wet", None),
}

# Countries whose name in CRU CY does not follow from our name. Where CRU CY splits a country into several
# units, the one with the most people stands for it. None: CRU CY does not have the country.
OTHER_UNITS = {
    "ABW": None,
    "ALA": None,
    "ASM": None,
    "ATA": None,
    "ATF": "Kerguelen_Isl",
    "BES": None,
    "BIH": "Bosnia-Herzegovinia",
    "BLM": None,
    "BRN": "Brunei",
    "BVT": None,
    "CAF": "Central_African_Rep",
    "CIV": "Ivory_Coast",
    "COD": "DR_Congo",
    "CPV": "Cape_Verde_Isl",
    "CUW": "Curacao_Isl",
    "CXR": "Christmas_Isl",
    "CYM": "Grand_Cayman",
    "CZE": "Czech_Republic",
    "FRO": "Faeroes",
    "FSM": "Chuuk_State",  # not Pohnpei and Kosrae, or Yap
    "GBR": "United_Kingdom",
    "GGY": None,
    "GUM": None,
    "HMD": "Heard_Isl",
    "IMN": None,
    "IOT": "Chagos_Archipelago",
    "JEY": None,
    "KOR": "South_Korea",
    "LAO": "Laos",
    "MAC": "Macau",
    "MAF": None,
    "MKD": "Macedonia",
    "MNP": "Northern_Marianas",
    "MYT": None,
    "NFK": "Norfolk_Isl",
    "PCN": None,  # CRU CY only has Ducie and Henderson, where nobody lives
    "PLW": "Palau_Isl",
    "PRI": "Puerto_Rica",
    "PRK": "North_Korea",
    "PSE": None,
    "PYF": "Society_Isl",  # Tahiti, not the Marquesas, Tuamotu or Tubuai
    "REU": "Reunion",
    "RUS": "Russia",
    "SGS": "South_Georgia",
    "SHN": "St_Helena",  # not Ascension or Tristan da Cunha
    "SJM": "Svalbard",  # not Jan Mayen
    "SPM": None,
    "STP": "Sao_Tome_+_Principe",
    "SWZ": "Swaziland",
    "SXM": None,
    "SYR": "Syria",
    "TCA": None,
    "TKL": "Tokelau_Isl",
    "TLS": "East_Timor",
    "TWN": None,
    "TZA": "Tanzania",
    "UMI": None,
    "USA": "USA",
    "VAT": None,
    "VCT": "St_Vincent",
    "VIR": "Virgin_Isl",  # St Thomas and the British islands next to it, not St Croix
    "VNM": "Vietnam",
    "VUT": "Vanatu",
    "WLF": "Isl_Wallis",  # not Futuna (Isl_de_Horn)
}


def build():
    """Build the climate covariates from the raw files.

    Returns:
        A table with `country` (ISO3), `year` (Int32), `feature`, `value` (Float64) and `source`,
        one row per available value, sorted by feature, country and year.
    """
    units = cru_units()  # [cru_countries, 2]
    portal = read_portal().filter(~pl.col("country").is_in(units["country"].to_list()))  # [values, 5]
    values = pl.concat([read_cru(units), portal])  # [values, 5]
    return (
        pl.concat([values, anomalies(values)])  # [2 * values, 5]
        .filter(pl.col("year").is_between(FIRST_YEAR, LAST_YEAR), pl.col("value").is_not_null())
        .sort("feature", "country", "year")  # [kept_values, 5]
    )


def cru_units():
    """Return the CRU CY unit of each country that CRU CY has.

    Returns:
        A table with `country` (ISO3) and `unit`, the name of the country in CRU CY.
    """
    name = (
        pl.col("name")
        .str.replace_all(r" \(.*?\)| \[.*?\]", "")
        .str.replace("Islands", "Isl")
        .str.replace("Saint", "St")
        .str.replace_all(" ", "_")
    )
    countries = pl.read_parquet(store.TABLES / "countries.parquet")  # [countries, 3]
    unit = pl.col("country").replace_strict(OTHER_UNITS, default=name, return_dtype=pl.String)
    return countries.select("country", unit=unit).drop_nulls("unit")  # [cru_countries, 2]


def read_cru(units):
    """Read the yearly values of CRU CY, which has one text file per country and variable.

    Args:
        units: The table of `cru_units`.

    Returns:
        A table with `country`, `year`, `feature`, `value` and `source`, from 1901 on. A value
        that CRU CY marks as missing is null.
    """
    # 1. One file per country and variable
    variables = pl.DataFrame(
        {"feature": list(FEATURES), "variable": [variable for variable, _ in FEATURES.values()]}
    )  # [features, 2]
    files = units.join(variables, how="cross")  # [files, 4]
    # 2. Read each file, downloading it first if it is missing
    lines = []  # per file, the lines after the four lines of text that come before the first year
    for unit, variable in files.select("unit", "variable").iter_rows():
        path = sources.raw_file("cru_cy", f"{variable}/crucy.v4.10.1901.2025.{unit}.{variable}.per")
        lines.append(path.read_text().splitlines()[4:])

    # 3. Cut the year and the yearly value out of every line
    # The columns are 5 characters for the year, then 17 of 8 characters. The last one is the yearly value.
    line = pl.col("line")
    return (
        files.with_columns(line=pl.Series(lines))
        .explode("line")  # [files * years, 5]
        .select(
            "country",
            year=line.str.slice(0, 5).str.strip_chars().cast(pl.Int32),
            feature="feature",
            value=line.str.slice(5 + 16 * 8, 8).str.strip_chars().cast(pl.Float64).replace(-999.0, None),
            source=pl.lit(CRU),
        )  # [files * years, 5]
    )


def read_portal():
    """Read the yearly values of the World Bank portal, which has one file per variable for all countries.

    Returns:
        A table with `country`, `year`, `feature`, `value` and `source`, from 1901 to 2022.
    """
    # 1. Read each variable as one row per country, then one row per country and year
    tables = []
    for feature, (_, variable) in FEATURES.items():
        if variable is None:
            continue
        series = json.loads(sources.raw_file("cckp", variable).read_text())["data"]  # country: {"1901-07": value}
        table = (
            pl.DataFrame({"country": list(series), "series": list(series.values())}, strict=False)
            .unnest("series")  # [countries, 1 + years]
            .unpivot(index="country", variable_name="month", value_name="value")
            .select(
                "country",
                year=pl.col("month").str.slice(0, 4).cast(pl.Int32),
                feature=pl.lit(feature),
                value=pl.col("value").cast(pl.Float64),
                source=pl.lit(PORTAL),
            )  # [countries * years, 5]
        )
        tables.append(table)

    # 2. The portal also has codes that are not in our list of countries
    return pl.concat(tables).filter(pl.col("country").is_in(store.country_codes()))  # [values, 5]


def anomalies(values):
    """Return how unusual each year was compared with the 30 years before it.

    Args:
        values: Values with `country`, `year`, `feature`, `value` and `source`, with one row for every
            year of a country and feature.

    Returns:
        A table with the same columns. `feature` ends in "_anomaly" and `value` is in standard deviations.
        It is null where one of the 30 years before is missing or all 30 are equal.
    """
    # 1. Describe the 30 years before each year
    before = pl.col("value").shift(1)  # the year itself must not be part of its own normal
    series = ["country", "feature"]
    normal = values.sort("country", "feature", "year").with_columns(
        mean=before.rolling_mean(NORMAL_YEARS).over(series),
        deviation=before.rolling_std(NORMAL_YEARS).over(series),
        lowest=before.rolling_min(NORMAL_YEARS).over(series),
        highest=before.rolling_max(NORMAL_YEARS).over(series),
    )  # [values, 9]
    # 2. Compare the year with them
    anomaly = (pl.col("value") - pl.col("mean")) / pl.col("deviation")
    return normal.select(
        "country",
        "year",
        feature=pl.col("feature") + "_anomaly",
        value=pl.when(pl.col("highest") > pl.col("lowest")).then(anomaly),
        source="source",
    )  # [values, 5]
