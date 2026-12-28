"""Builds the visa covariate: whether a nationality needs a visa to enter a country in a year.

DEMIG VISA covers 1990 to 2013 and the Passport Index covers 2017 onwards. A pair and year without
data has no row, so there is nothing for 2014 to 2016.
"""

import polars as pl

from deep_migration.data.gravity import sources, store

DEMIG = "DEMIG VISA"
PASSPORT_INDEX = "Passport Index"

# The sheet also has a 2014 column, but it is nearly empty.
DEMIG_YEARS = range(1990, 2014)

# DEMIG country names whose code cannot be taken from the file. All other wrong codes (North Korea as
# PNG, shifted blocks of origin codes) are repaired by giving each name its most frequent code.
# A former state counts as the country that continues it. The others keep their old code and are
# dropped: Czechoslovakia, East Germany, the two Yemens and the Netherlands Antilles.
DEMIG_NAME_CODES = {
    "Dominican Republic": "DOM",  # coded as Dominica
    "Romania": "ROU",  # coded ROM
    "German Federal Republic": "DEU",  # as origin, 1990 to 1992, before Germany has its own rows
    "Germany Federal Republic": "DEU",  # the same as destination
    "USSR": "RUS",  # 1990 to 1992
    "Yugoslavia": "SRB",  # 1990 to 2003
    "Serbia and Montenegro": "SRB",  # 2004 to 2006
    "Vietnam, Rep of (South Vietnam)": None,  # coded VNM like the Socialist Republic
}

# The first of these files that a Passport Index snapshot has is read.
SNAPSHOT_FILES = (
    "passport-index-tidy-iso3.csv",
    "passport-index-matrix-iso3.csv",
    "passport-index-ISO-alpha-3.csv",
)

# Snapshots up to this date hold number codes. Later ones hold words and numbers of days.
LAST_CODED_SNAPSHOT = "2019-12-17"

# Between these snapshots the file mixes up electronic authorisation and visa on arrival: Australia
# and Canada, which ask many countries for the first, are listed with the second.
SWAPPED_SNAPSHOTS = ("2019-11-23", "2020-05-09")
SWAPPED_REQUIREMENTS = {"1": "2", "2": "1", "eta": "voa", "voa": "eta"}

# 1 means that a visa is needed. Code 1 is visa on arrival and code 2 electronic authorisation.
CODE_MEANINGS = {"0": 1, "1": 0, "2": 1, "3": 0}
WORD_MEANINGS = {
    "visa required": 1,
    "vr": 1,
    "e-visa": 1,
    "eta": 1,
    "evw": 1,
    "hayya entry permit": 1,
    "no admission": 1,
    "covid ban": 1,
    "visa on arrival": 0,
    "voa": 0,
    "visa free": 0,
    "vf": 0,
}

# The single recent file is from December 2026.
LATEST_SNAPSHOT = "2026-12"


def build():
    """Build the visa covariate from the raw files.

    Returns:
        A table with `origin` (ISO3 of the traveller's nationality), `destination` (ISO3 of the
        country that issues the visa), `year` (Int32), `visa_needed` (Int8, 0 or 1) and `source`,
        one row per pair and year with data, sorted by year, origin and destination.

    Raises:
        ValueError: If the Passport Index holds a requirement that is not known.
    """
    # The two sources share no year, so neither has to replace the other.
    countries = store.country_codes()
    return (
        pl.concat([read_demig(), read_passport_index()])  # [pair_years, 5]
        .filter(
            pl.col("origin").is_in(countries),
            pl.col("destination").is_in(countries),
            pl.col("origin") != pl.col("destination"),
        )
        .select("origin", "destination", "year", "visa_needed", "source")
        .sort("year", "origin", "destination")  # [pair_years, 5]
    )


def read_demig():
    """Read the visa policies of DEMIG VISA. Exit permits are left out.

    Returns:
        A table with `origin`, `destination`, `year`, `visa_needed` and `source`. If the sheet has
        several rows for a pair and year, the highest value counts. Blank cells give no row. Codes of
        dissolved states are still in it.
    """
    # 1. Load only the columns that are used, all as text
    years = [str(year) for year in DEMIG_YEARS]
    names_and_codes = [
        "Country of visa issuance",
        "UN 3-digit code",
        "Nationality of traveller",
        "UN 3-digit code_1",
        "Policy measure",
    ]
    sheet = pl.read_excel(
        sources.raw_file("demig_visa"),
        sheet_name="DEMIG VISA",
        columns=names_and_codes + years,
        read_options={"header_row": 1},
        infer_schema_length=0,
    )  # [rows, 5 + years]
    # 2. Repair the codes, turn the year columns into rows and keep one value per pair and year
    return (
        sheet.filter(pl.col("Policy measure") == "Visa")
        .with_columns(
            origin=demig_code("Nationality of traveller", "UN 3-digit code_1"),
            destination=demig_code("Country of visa issuance", "UN 3-digit code"),
        )
        .unpivot(on=years, index=["origin", "destination"], variable_name="year")  # [rows * years, 4]
        .with_columns(
            pl.col("year").cast(pl.Int32),
            pl.col("value").str.strip_chars().replace("", None).cast(pl.Float64),
        )
        .drop_nulls("value")
        .group_by("origin", "destination", "year")
        .agg(visa_needed=(pl.col("value").max() > 0).cast(pl.Int8))  # [pair_years, 4]
        .with_columns(source=pl.lit(DEMIG))
    )


def demig_code(name_column, code_column):
    """Return the expression for the repaired ISO3 code of a DEMIG country.

    Args:
        name_column: Column with the country name.
        code_column: Column with the file's code for that name.

    Returns:
        A string expression: the code from `DEMIG_NAME_CODES`, or else the code the file gives the
        name most often.
    """
    name = pl.col(name_column).str.strip_chars()
    usual_code = pl.col(code_column).str.strip_chars().mode().first().over(name)
    return name.replace_strict(DEMIG_NAME_CODES, default=usual_code, return_dtype=pl.String)


def read_passport_index():
    """Read all Passport Index snapshots and take the majority of each year.

    Returns:
        A table with `origin`, `destination`, `year`, `visa_needed` and `source`. A tie between the
        snapshots of a year means that a visa is needed.

    Raises:
        ValueError: If a snapshot holds a requirement that is not known.
    """
    # 1. Read every snapshot, labelled with its date
    snapshots = []
    for folder in sorted(sources.raw_file("passport_index").iterdir()):
        found = [folder / name for name in SNAPSHOT_FILES if (folder / name).exists()]
        snapshots.append(read_snapshot(found[0]).with_columns(snapshot=pl.lit(folder.name)))
    latest = read_snapshot(sources.raw_file("passport_index_latest"))
    snapshots.append(latest.with_columns(snapshot=pl.lit(LATEST_SNAPSHOT)))

    # 2. Translate each requirement. A bare number is a code in old files and a number of days later
    text = pl.col("requirement").str.strip_chars().str.to_lowercase()
    first_swapped, last_swapped = SWAPPED_SNAPSHOTS
    is_swapped = (pl.col("snapshot") >= first_swapped) & (pl.col("snapshot") <= last_swapped)
    text = pl.when(is_swapped).then(text.replace(SWAPPED_REQUIREMENTS)).otherwise(text)
    days_meaning = pl.when(text.str.contains(r"^\d+$")).then(0)
    requirements = (
        pl.concat(snapshots)  # [snapshot_pairs, 4]
        .filter(pl.col("origin") != pl.col("destination"))
        .with_columns(
            year=pl.col("snapshot").str.slice(0, 4).cast(pl.Int32),
            visa_needed=pl.when(pl.col("snapshot") <= LAST_CODED_SNAPSHOT)
            .then(text.replace_strict(CODE_MEANINGS, default=None, return_dtype=pl.Int8))
            .otherwise(text.replace_strict(WORD_MEANINGS, default=days_meaning, return_dtype=pl.Int8)),
        )
    )
    # 3. Stop on any requirement without a meaning
    unknown = requirements.filter(pl.col("visa_needed").is_null())
    if not unknown.is_empty():
        texts = unknown.select("snapshot", "requirement").unique("requirement").sort("snapshot").rows()
        raise ValueError(f"Unknown Passport Index requirements (snapshot, text): {texts}")
    # 4. Take the majority of each year
    return (
        requirements.group_by("origin", "destination", "year")
        .agg(visa_needed=(pl.col("visa_needed").mean() >= 0.5).cast(pl.Int8))  # [pair_years, 4]
        .with_columns(source=pl.lit(PASSPORT_INDEX))
    )


def read_snapshot(path):
    """Read one Passport Index file, which is either a tidy list or a matrix.

    Args:
        path: CSV file of one snapshot.

    Returns:
        A table with `origin`, `destination` and `requirement`, all text.
    """
    # 1. A tidy file already has one row per pair
    table = pl.read_csv(path, infer_schema_length=0)
    if "Destination" in table.columns:
        table.columns = ["origin", "destination", "requirement"]
        return table
    # 2. A matrix has one row per passport and one column per destination
    # The 2018-06-01 matrix calls Sudan "SSD" like South Sudan, in its second column and row.
    repeated = pl.col("Passport").is_duplicated() & ~pl.col("Passport").is_first_distinct()
    return (
        table.rename({"SSD_duplicated_0": "SDN"}, strict=False)  # [origins, 1 + destinations]
        .with_columns(Passport=pl.when(repeated).then(pl.lit("SDN")).otherwise("Passport"))
        .unpivot(index="Passport", variable_name="destination", value_name="requirement")
        .rename({"Passport": "origin"})  # [origins * destinations, 3]
    )
