"""Gives migrants from dissolved states to the countries that exist today.

Some destinations file migrants under Yugoslavia or the Soviet Union, also long after those states
ended. Such a number is split over the present countries, in the proportions in which the destination
reports them in the nearest years. The share of a country that it does report in that year is left
out, because that number may contain it. So reported numbers never change.
"""

import polars as pl

# The present countries of every former state. Yugoslavia is last because it contains Serbia and
# Montenegro: where a destination lists both, their countries get their part from the smaller state only.
SUCCESSORS = {
    "CSK": ("CZE", "SVK"),
    "SCG": ("SRB", "MNE", "XKX"),
    "SUN": (
        "ARM", "AZE", "BLR", "EST", "GEO", "KAZ", "KGZ", "LTU", "LVA", "MDA", "RUS", "TJK", "TKM", "UKR", "UZB",
    ),
    "YUG": ("BIH", "HRV", "MKD", "MNE", "SRB", "SVN", "XKX"),
}  # fmt: skip

# The total of all origins, and the people in it whose country is not known.
WORLD = "W"
WITHOUT_COUNTRY = ("STLS", "W_X")

# The proportions come from this many reported years, those nearest in time.
NEAREST_YEARS = 3

CELL = ["destination", "year"]


def is_former_state(code):
    """Return whether a code is one of the former states. The OECD writes them with an ending, as in YUG_F."""
    return code.removesuffix("_F") in SUCCESSORS


def split_former_states(table, countries, first_year, last_year):
    """Split the numbers of former states over present countries.

    Only the training years are used, both for the numbers and for the proportions. Later flows are
    therefore always reported ones.

    Args:
        table: Table with `origin`, `destination`, `year` and `flow`, with all codes of the source.
        countries: The codes of the present countries.
        first_year: First training year of the split.
        last_year: Last training year of the split.

    Returns:
        A table with the same columns and one row per country, destination and year that gets
        migrants. In `table` their flow is missing or 0. Numbers for which the destination never
        reports any present country are not split.
    """
    table = table.filter(pl.col("year").is_between(first_year, last_year), pl.col("flow") > 0)
    reported = table.filter(pl.col("origin").is_in(countries))
    state = pl.col("origin").str.strip_suffix("_F")
    numbers = table.filter(state.is_in(list(SUCCESSORS)))
    numbers = numbers.select(*CELL, state=state.cast(pl.Enum(list(SUCCESSORS))), migrants="flow")

    # 1. Find the usual flow of the present countries of each number
    successors = pl.DataFrame({"state": list(SUCCESSORS), "origin": list(SUCCESSORS.values())}).explode("origin")
    successors = successors.with_columns(pl.col("state").cast(numbers.schema["state"]))
    history = reported.filter(pl.col("origin") != pl.col("destination"))
    history = history.rename({"year": "reported_year", "flow": "usual_flow"})
    shares = numbers.join(successors, on="state").join(history, on=["origin", "destination"])
    shares = shares.sort((pl.col("year") - pl.col("reported_year")).abs(), "reported_year")
    shares = shares.group_by(*CELL, "state", "migrants", "origin").agg(pl.col("usual_flow").head(NEAREST_YEARS).mean())
    shares = shares.sort(*CELL, "state", "origin")  # sums in a fixed order give the same digits on every run

    # 2. Give every country its share, except those that are reported in that year
    share = pl.col("usual_flow") / pl.col("usual_flow").sum().over(*CELL, "state")
    pieces = shares.with_columns(flow=pl.col("migrants") * share)
    pieces = pieces.join(reported, on=["origin", *CELL], how="anti", maintain_order="left")
    pieces = pieces.unique(["origin", *CELL], keep="first", maintain_order=True)

    # 3. Shrink the pieces where they are more than the total of all origins leaves open
    pieces = pieces.join(_open_migrants(table, reported), on=CELL, how="left", maintain_order="left")
    fitting = (pl.col("open") / pl.col("flow").sum().over(CELL)).clip(0, 1).fill_null(1)
    pieces = pieces.with_columns(pl.col("flow") * fitting)
    return pieces.filter(pl.col("flow") > 0).select("origin", *CELL, "flow")


def _open_migrants(table, reported):
    """Return how many migrants of the total of all origins are not listed under any present country.

    Args:
        table: The flows above zero in the training years, with all codes.
        reported: Its rows about present countries.

    Returns:
        A table with `destination`, `year` and `open`. It has no row where the source has no total.
    """
    without_country = table.filter(pl.col("origin").is_in(WITHOUT_COUNTRY))
    listed = pl.concat([reported, without_country]).group_by(CELL).agg(listed=pl.col("flow").sum())
    totals = table.filter(pl.col("origin") == WORLD).join(listed, on=CELL, how="left")
    return totals.select(*CELL, open=pl.col("flow") - pl.col("listed").fill_null(0))
