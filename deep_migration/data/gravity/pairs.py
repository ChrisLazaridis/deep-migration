"""Builds the covariates of a corridor that never change: distance, border, language and colonial tie.

All four are symmetric, so each is worked out once per pair of countries and then mirrored.
"""

import json
import tempfile
import zipfile

import polars as pl

from deep_migration.data.gravity import sources, store

# The last year of CEPII Gravity. Every country it knows that still exists does so in this year.
GRAVITY_YEAR = 2021
EARTH_RADIUS_KM = 6371.0

GRAVITY = "CEPII Gravity 2022"
GEODIST = "CEPII GeoDist"
WORLD_BANK = "World Bank coordinates"
RELATED_COUNTRY = "CEPII Gravity 2022, related country"
SET_BY_HAND = "set by hand"

# CEPII GeoDist writes these countries with their old codes.
GEODIST_CODES = {"ROM": "ROU", "ZAR": "COD", "TMP": "TLS", "PAL": "PSE", "YUG": "SRB"}

# Kosovo is not in CEPII. The Isle of Man and the US Virgin Islands are not either, but as islands
# they have no land border.
KOSOVO_NEIGHBOURS = ("ALB", "MKD", "MNE", "SRB")

# CEPII calls these neighbours, but they do not share a land border: Serbia without Kosovo, two pairs
# across the Caspian Sea, the base at Guantanamo, Western Sahara in between, and Kazungula.
NOT_NEIGHBOURS = (
    ("ALB", "SRB"),
    ("AZE", "KAZ"),
    ("AZE", "TKM"),
    ("CUB", "USA"),
    ("MAR", "MRT"),
    ("NAM", "ZWE"),
)

# CEPII has no languages for these, so they take those of a related country. Liechtenstein takes
# Germany's and not Switzerland's, because German is its only official language.
LANGUAGE_MODELS = {
    "ASM": "USA",
    "GUM": "USA",
    "VIR": "USA",
    "IOT": "GBR",
    "IMN": "GBR",
    "BES": "NLD",
    "CUW": "NLD",
    "SXM": "NLD",
    "LIE": "DEU",
    "MCO": "FRA",
    "MYT": "FRA",
    "VAT": "ITA",
    "XKX": "ALB",
}
# Colonial ties of the territories that CEPII does not know. As GeoDist does for other
# dependencies, a territory is tied to every country that ever ruled it. Kosovo has no tie.
TERRITORY_TIES = (("GBR", "IMN"), ("DNK", "VIR"), ("USA", "VIR"))


def build():
    """Build the fixed covariates of every corridor with a known distance.

    Returns:
        A table with one row per ordered pair of different countries, [2 * pairs, 11], sorted by
        `origin` and `destination`. `distance_km` is the distance between the capitals.
        `shares_border`, `common_official_language`, `common_spoken_language` and `colonial_tie`
        are 0 or 1. `distance_source`, `border_source`, `language_source` and
        `colonial_tie_source` name where each value comes from.
    """
    gravity = _read_gravity()
    pairs = _add_distance(_country_pairs(), gravity, _read_capitals())
    pairs = _add_border(pairs, gravity)
    pairs = _add_languages(pairs, gravity)
    pairs = _add_colonial_tie(pairs, gravity, _read_geodist())
    pairs = pairs.select(
        "origin",
        "destination",
        "distance_km",
        pl.col(store.FIXED_PAIR_FEATURES[1:]).cast(pl.Int8),
        "distance_source",
        "border_source",
        "language_source",
        "colonial_tie_source",
    )
    mirrored = pairs.rename({"origin": "destination", "destination": "origin"}).select(pairs.columns)
    return pl.concat([pairs, mirrored]).sort("origin", "destination")  # [2 * pairs, 11]


def _country_pairs():
    """Return every pair of different countries once.

    Returns:
        A table with `origin` and `destination`, [pairs, 2], where `origin` is the code that comes
        first in the alphabet.
    """
    codes = pl.DataFrame({"origin": store.country_codes()})  # [countries, 1]
    pairs = codes.join(codes.rename({"origin": "destination"}), how="cross")  # [countries ** 2, 2]
    return pairs.filter(pl.col("origin") < pl.col("destination"))  # [pairs, 2]


def _read_gravity():
    """Read the columns of CEPII Gravity that describe a pair of countries.

    The CSV has over a gigabyte, so it is unpacked next to the raw files and removed again.

    Returns:
        A table with `origin`, `destination`, `distcap`, `contig`, `comlang_off`, `comlang_ethno`
        and `col_dep_ever`, [gravity_pairs, 7], for the countries that exist in `GRAVITY_YEAR`.
        Of a split state, this is the latest one.
    """
    with tempfile.TemporaryDirectory(dir=sources.RAW_FOLDER) as folder:
        with zipfile.ZipFile(sources.raw_file("cepii_gravity")) as archive:
            csv_path = archive.extract("Gravity_V202211.csv", folder)
        values = pl.scan_csv(
            csv_path,
            schema_overrides={
                "distcap": pl.Float64,
                "contig": pl.Int8,
                "comlang_off": pl.Int8,
                "comlang_ethno": pl.Int8,
                "col_dep_ever": pl.Int8,
            },
        )
        return (
            values.filter(
                pl.col("year") == GRAVITY_YEAR,
                pl.col("country_exists_o") == 1,
                pl.col("country_exists_d") == 1,
            )
            .select(
                pl.col("iso3_o").alias("origin"),
                pl.col("iso3_d").alias("destination"),
                "distcap",
                "contig",
                "comlang_off",
                "comlang_ethno",
                "col_dep_ever",
            )
            .collect()  # [gravity_pairs, 7]
        )


def _read_geodist():
    """Read the colonial ties of CEPII GeoDist, with today's country codes.

    Returns:
        A table with `origin`, `destination` and `colony`, [geodist_pairs, 3].
    """
    with zipfile.ZipFile(sources.raw_file("cepii_geodist")) as archive:
        values = pl.read_excel(archive.read("dist_cepii.xls"))
    return values.select(
        pl.col("iso_o").replace(GEODIST_CODES).alias("origin"),
        pl.col("iso_d").replace(GEODIST_CODES).alias("destination"),
        "colony",
    )  # [geodist_pairs, 3]


def _read_capitals():
    """Read where the capitals are according to the World Bank.

    Some of its coordinates are wrong (those of Venezuela and Bolivia put their distances off
    by about 300 km), which is why it is only used where CEPII has no distance.

    Returns:
        A table with `country`, `latitude` and `longitude` in degrees, [capitals, 3].
    """
    _, countries = json.loads(sources.raw_file("world_bank_capitals").read_text(encoding="utf-8"))
    return (
        pl.DataFrame(countries)
        .filter(pl.col("latitude") != "")
        .select(
            pl.col("id").alias("country"),
            pl.col("latitude").cast(pl.Float64),
            pl.col("longitude").cast(pl.Float64),
        )  # [capitals, 3]
    )


def _great_circle_km():
    """Return the great-circle distance between the origin and destination capitals.

    Returns:
        An expression in km, [pairs], over the columns `origin_latitude`, `origin_longitude`,
        `destination_latitude` and `destination_longitude`, which are in degrees. It is null where
        one of them is.
    """
    origin_latitude = pl.col("origin_latitude").radians()  # [pairs]
    origin_longitude = pl.col("origin_longitude").radians()  # [pairs]
    destination_latitude = pl.col("destination_latitude").radians()  # [pairs]
    destination_longitude = pl.col("destination_longitude").radians()  # [pairs]
    latitude_part = ((destination_latitude - origin_latitude) / 2).sin().pow(2)  # [pairs]
    longitude_part = ((destination_longitude - origin_longitude) / 2).sin().pow(2)  # [pairs]
    haversine = latitude_part + origin_latitude.cos() * destination_latitude.cos() * longitude_part
    return 2 * EARTH_RADIUS_KM * haversine.sqrt().arcsin()  # [pairs]


def _add_distance(pairs, gravity, capitals):
    """Add the distance between capitals and drop the pairs for which none is known.

    Args:
        pairs: Table with `origin` and `destination`, [pairs, 2].
        gravity: Table from `_read_gravity`, [gravity_pairs, 7].
        capitals: Table from `_read_capitals`, [capitals, 3].

    Returns:
        The pairs with a known distance, with `distance_km` and `distance_source` added.
    """
    for end in ("origin", "destination"):
        capital_of_end = capitals.rename(
            {"country": end, "latitude": f"{end}_latitude", "longitude": f"{end}_longitude"}
        )  # [capitals, 3]
        pairs = pairs.join(capital_of_end, on=end, how="left")
    distances = gravity.select("origin", "destination", "distcap")  # [gravity_pairs, 3]
    return (
        pairs.join(distances, on=["origin", "destination"], how="left")
        .with_columns(
            distance_km=pl.coalesce("distcap", _great_circle_km()),
            distance_source=pl.when(pl.col("distcap").is_not_null())
            .then(pl.lit(GRAVITY))
            .otherwise(pl.lit(WORLD_BANK)),
        )
        .filter(pl.col("distance_km").is_not_null())  # [known_pairs, columns]
    )


def _add_border(pairs, gravity):
    """Add whether the two countries share a land border.

    Args:
        pairs: Table with `origin` and `destination`, [pairs, columns].
        gravity: Table from `_read_gravity`, [gravity_pairs, 7].

    Returns:
        The pairs with `shares_border` and `border_source` added.
    """
    kosovo = (pl.col("origin") == "XKX") | (pl.col("destination") == "XKX")  # [pairs]
    kosovo_neighbour = pl.col("origin").is_in(KOSOVO_NEIGHBOURS) | pl.col("destination").is_in(
        KOSOVO_NEIGHBOURS
    )  # [pairs]
    not_neighbours = pl.DataFrame(NOT_NEIGHBOURS, schema=["origin", "destination"], orient="row")
    borders = gravity.select("origin", "destination", "contig").join(
        not_neighbours, on=["origin", "destination"], how="anti"
    )  # [gravity_pairs - 6, 3]
    return pairs.join(borders, on=["origin", "destination"], how="left").with_columns(
        # Still without a value here: `NOT_NEIGHBOURS` and the two islands.
        shares_border=pl.when(kosovo).then(kosovo_neighbour).otherwise(pl.col("contig").fill_null(0)),
        border_source=pl.when(pl.col("contig").is_null()).then(pl.lit(SET_BY_HAND)).otherwise(pl.lit(GRAVITY)),
    )  # [pairs, columns]


def _add_languages(pairs, gravity):
    """Add whether the two countries share an official and a spoken language.

    A territory in `LANGUAGE_MODELS` is looked up as its related country. A pair that then becomes
    one and the same country shares both.

    Args:
        pairs: Table with `origin` and `destination`, [pairs, columns].
        gravity: Table from `_read_gravity`, [gravity_pairs, 7].

    Returns:
        The pairs with `common_official_language`, `common_spoken_language` and `language_source`
        added.
    """
    languages = gravity.select(
        pl.col("origin").alias("origin_model"),
        pl.col("destination").alias("destination_model"),
        "comlang_off",
        "comlang_ethno",
    )  # [gravity_pairs, 4]
    pairs = pairs.with_columns(
        origin_model=pl.col("origin").replace(LANGUAGE_MODELS),
        destination_model=pl.col("destination").replace(LANGUAGE_MODELS),
    ).join(languages, on=["origin_model", "destination_model"], how="left")

    same_model = pl.col("origin_model") == pl.col("destination_model")  # [pairs]
    copied = (pl.col("origin") != pl.col("origin_model")) | (
        pl.col("destination") != pl.col("destination_model")
    )  # [pairs]
    return pairs.with_columns(
        common_official_language=pl.when(same_model).then(1).otherwise("comlang_off"),
        common_spoken_language=pl.when(same_model).then(1).otherwise("comlang_ethno"),
        language_source=pl.when(copied).then(pl.lit(RELATED_COUNTRY)).otherwise(pl.lit(GRAVITY)),
    )  # [pairs, columns]


def _add_colonial_tie(pairs, gravity, geodist):
    """Add whether one of the two countries was ever the coloniser of the other.

    GeoDist's `colony` comes first. Pairs it does not cover take Gravity's `col_dep_ever`, which
    agrees with it on 203 of the 252 shared pairs that either of them calls a tie. Pairs that
    neither covers take `TERRITORY_TIES`.

    Args:
        pairs: Table with `origin` and `destination`, [pairs, columns].
        gravity: Table from `_read_gravity`, [gravity_pairs, 7].
        geodist: Table from `_read_geodist`, [geodist_pairs, 3].

    Returns:
        The pairs with `colonial_tie` and `colonial_tie_source` added.
    """
    gravity_ties = gravity.select("origin", "destination", "col_dep_ever")  # [gravity_pairs, 3]
    hand_ties = pl.DataFrame(
        TERRITORY_TIES, schema=["origin", "destination"], orient="row"
    ).with_columns(hand_tie=pl.lit(1))  # [hand_pairs, 3]
    return (
        pairs.join(geodist, on=["origin", "destination"], how="left")
        .join(gravity_ties, on=["origin", "destination"], how="left")
        .join(hand_ties, on=["origin", "destination"], how="left")
        .with_columns(
            colonial_tie=pl.coalesce("colony", "col_dep_ever", "hand_tie", pl.lit(0)),
            colonial_tie_source=pl.when(pl.col("colony").is_not_null())
            .then(pl.lit(GEODIST))
            .when(pl.col("col_dep_ever").is_not_null())
            .then(pl.lit(GRAVITY))
            .when(pl.col("hand_tie").is_not_null())
            .then(pl.lit(SET_BY_HAND))
            .otherwise(pl.lit("no source, so no tie")),
        )  # [pairs, columns]
    )
