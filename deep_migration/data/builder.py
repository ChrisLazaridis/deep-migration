"""Turns a CSV of yearly flows into a dataset."""

import logging

import polars as pl

from deep_migration import registry
from deep_migration.data import dataset
from deep_migration.data import masks
from deep_migration.data.gravity import store

COLUMNS = ["origin", "destination", "year", "inflow"]
OECD_NAMES = {
    "CITIZENSHIP": "origin",
    "REF_AREA": "destination",
    "TIME_PERIOD": "year",
    "OBS_VALUE": "inflow",
}
# In OECD files these columns mark the rows with total inflows of all people.
OECD_TOTALS = {"MEASURE": "B11", "SEX": "_T", "BIRTH_PLACE": "_Z", "EDUCATION_LEV": "_Z"}

logger = logging.getLogger(__name__)


def build_dataset(csv_path, name, split):
    """Read a CSV, check it, and save it as a dataset.

    Args:
        csv_path: CSV with the columns origin, destination, year and inflow, or an OECD file.
        name: Name of the new dataset.
        split: The `YearSplit` of the dataset.

    Returns:
        The new `Dataset`.
    """
    folder = registry.dataset_folder(name)
    if folder.exists():
        raise FileExistsError(f"The dataset '{name}' already exists in {folder}. Choose another name or delete it.")
    flows = read_flows(csv_path)
    _check_flows(flows, split)
    new = dataset.Dataset(name, split, flows, masks.first_active_years(flows))
    new.save()
    return new


def read_flows(csv_path):
    """Read a CSV with yearly flows.

    Rows whose origin or destination is not a country, such as world totals, are dropped, and so are
    people who stay in their country.

    Returns:
        A table with `origin`, `destination`, `year` and `flow`, sorted. A blank inflow stays empty.
    """
    raw = pl.read_csv(csv_path, infer_schema=False)
    for column, total in OECD_TOTALS.items():
        if column in raw.columns:
            raw = raw.filter(pl.col(column) == total)
    if "UNIT_MULT" in raw.columns and (raw["UNIT_MULT"] != "0").any():
        raise ValueError("The CSV counts people in thousands or another unit. Convert it to persons first.")
    raw = raw.rename(OECD_NAMES, strict=False)
    missing = [column for column in COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError(f"The CSV has no column for: {', '.join(missing)}. Expected {COLUMNS} or OECD names.")

    table = raw.select(pl.col(COLUMNS).str.strip_chars()).select(
        pl.col("origin", "destination").str.to_uppercase().replace("XKV", "XKX"),
        pl.col("year").cast(pl.Int32),
        pl.col("inflow").replace("", None).cast(pl.Float64).alias("flow"),
    )
    countries = store.country_codes()
    codes = set(table["origin"]) | set(table["destination"])
    unknown = sorted(codes - set(countries))
    if unknown:
        logger.info("Left out the rows with codes that are not ISO3 countries: %s.", ", ".join(unknown))
    is_corridor = (
        pl.col("origin").is_in(countries)
        & pl.col("destination").is_in(countries)
        & (pl.col("origin") != pl.col("destination"))
    )
    return table.filter(is_corridor).unique().sort("origin", "destination", "year")


def _check_flows(flows, split):
    """Stop with a clear message if the flows cannot be used with the split."""
    twice = flows.filter(pl.struct("origin", "destination", "year").is_duplicated())
    if len(twice):
        raise ValueError(f"Some corridors have two different flows in one year, for example: {twice.row(0)}.")
    if (flows["flow"] < 0).any():
        raise ValueError("The CSV has negative inflows.")
    needed = set(range(split.train[0], split.evaluation[1] + 1))
    absent = sorted(needed - set(flows["year"]))
    if absent:
        raise ValueError(f"The CSV has no flows for these years of the split: {absent}.")
    first, last = store.covered_years()
    if split.train[0] < first or split.evaluation[1] > last + 1:
        raise ValueError(f"The split must lie between {first} and {last + 1}, the years with covariates.")


def countries_without_covariates(countries):
    """Return the countries for which the covariate tables have no population."""
    known = set(store.country_features(["population"])["country"])
    return [country for country in countries if country not in known]
