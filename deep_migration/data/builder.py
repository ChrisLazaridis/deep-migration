"""Turns a CSV of yearly flows into a dataset."""

import logging

import polars as pl

from deep_migration import registry
from deep_migration.data import dataset, former_states, masks
from deep_migration.data.gravity import store

COLUMNS = ["origin", "destination", "year", "inflow"]
CORRIDOR_YEAR = ["origin", "destination", "year"]
OECD_NAMES = {
    "CITIZENSHIP": "origin",
    "REF_AREA": "destination",
    "TIME_PERIOD": "year",
    "OBS_VALUE": "inflow",
}
BEYER_NAMES = {
    "Origin": "origin",
    "Destination": "destination",
    "Year": "year",
    "Flow_estimate": "inflow",
}
# In OECD files these columns mark the rows with total inflows of all people.
OECD_TOTALS = {"MEASURE": "B11", "SEX": "_T", "BIRTH_PLACE": "_Z", "EDUCATION_LEV": "_Z"}

logger = logging.getLogger(__name__)


def build_dataset(csv_path, name, split, split_former_states=True):
    """Read a CSV, check it, and save it as a dataset.

    Args:
        csv_path: CSV with the columns origin, destination, year and inflow, an OECD file, or the
            file of Beyer et al.
        name: Name of the new dataset.
        split: The `YearSplit` of the dataset.
        split_former_states: Whether to split the migrants of former states over present countries.
            The estimates are then also saved on their own, as `former_states.parquet`. If this is
            false, these migrants are left out.

    Returns:
        The new `Dataset`.
    """
    folder = registry.dataset_folder(name)
    if folder.exists():
        raise FileExistsError(f"The dataset '{name}' already exists in {folder}. Choose another name or delete it.")
    table = read_table(csv_path)
    if split_former_states:
        estimates = former_states.split_former_states(table, store.country_codes(), *split.train)
        logger.info("Split %d migrants of former states over present countries.", estimates["flow"].sum())
        table = table.filter(~former_states.is_former_state()).join(estimates, on=CORRIDOR_YEAR, how="anti")
        table = pl.concat([table, estimates.select(table.columns)])
    flows = _keep_corridors(table)
    _check_flows(flows, split)
    new = dataset.Dataset(name, split, flows, masks.active_corridors(flows, *split.train))
    new.save()
    if split_former_states:
        estimates.write_parquet(folder / "former_states.parquet")
    return new


def read_table(csv_path):
    """Read a CSV with yearly flows, with all codes it has.

    Args:
        csv_path: CSV with the columns origin, destination, year and inflow, an OECD file, or the
            file of Beyer et al.

    Returns:
        A table with `origin`, `destination`, `year` and `flow`. A blank inflow stays empty.
    """
    raw = pl.read_csv(csv_path, infer_schema=False)
    for column, total in OECD_TOTALS.items():
        if column in raw.columns:
            raw = raw.filter(pl.col(column) == total)
    if "UNIT_MULT" in raw.columns and (raw["UNIT_MULT"] != "0").any():
        raise ValueError("The CSV counts people in thousands or another unit. Convert it to persons first.")
    is_beyer = "Flow_estimate" in raw.columns
    raw = raw.rename(BEYER_NAMES if is_beyer else OECD_NAMES, strict=False)
    missing = [column for column in COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError(
            f"The CSV has no column for: {', '.join(missing)}. Expected {COLUMNS}, OECD names or those of Beyer et al."
        )

    table = raw.select(pl.col(COLUMNS).str.strip_chars()).select(
        pl.col("origin", "destination").str.to_uppercase().replace("XKV", "XKX"),
        pl.col("year").cast(pl.Int32),
        pl.col("inflow").replace("", None).cast(pl.Float64).alias("flow"),
    )
    if is_beyer:  # one row per sex
        table = table.group_by(CORRIDOR_YEAR).agg(pl.col("flow").sum())
    table = table.unique()
    twice = table.filter(pl.struct(CORRIDOR_YEAR).is_duplicated())
    if len(twice):
        raise ValueError(f"Some corridors have two different flows in one year, for example: {twice.row(0)}.")
    return table


def _keep_corridors(table):
    """Return the flows between two different present countries, sorted.

    The other rows are dropped: codes that are not countries, such as world totals, and people who
    stay in their country.
    """
    countries = store.country_codes()
    unknown = sorted((set(table["origin"]) | set(table["destination"])) - set(countries))
    if unknown:
        logger.info("Left out the rows with codes that are not ISO3 countries: %s.", ", ".join(unknown))
    is_corridor = (
        pl.col("origin").is_in(countries)
        & pl.col("destination").is_in(countries)
        & (pl.col("origin") != pl.col("destination"))
    )
    return table.filter(is_corridor).sort(CORRIDOR_YEAR)


def _check_flows(flows, split):
    """Stop with a clear message if the flows cannot be used with the split."""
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
