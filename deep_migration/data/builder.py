"""Turns a CSV of flows into a dataset."""

import dataclasses
import itertools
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
        split: The `YearSplit` of the dataset. If it has no periods and the years of the CSV within
            it are all more than one year apart, they are taken as the first years of periods. With
            periods, the CSV has either every year of the split, or one row per period that counts
            everyone who moved in it. Either way the dataset keeps migrants per year.
        split_former_states: Whether to split the migrants of former states over present countries.
            The estimates are then also saved on their own, as `former_states.parquet`. If this is
            false, these migrants are left out.

    Returns:
        The new `Dataset`.

    Raises:
        FileExistsError: If there is a dataset of that name.
        ValueError: If the CSV cannot be read, or its flows do not fit the split.
    """
    folder = registry.dataset_folder(name)
    if folder.exists():
        raise FileExistsError(f"The dataset '{name}' already exists in {folder}. Choose another name or delete it.")
    table = read_table(csv_path, mid_year=bool(split.period_starts))
    split = _find_periods(table, split)
    table = _per_year(table, split)
    if split_former_states:
        estimates = former_states.split_former_states(table, store.country_codes(), *split.train)
        logger.info("Split %d migrants of former states over present countries.", estimates["flow"].sum())
        table = table.filter(~former_states.is_former_state()).join(estimates, on=CORRIDOR_YEAR, how="anti")
        table = pl.concat([table, estimates.select(table.columns)])
    flows = _keep_corridors(table)
    _check_flows(flows, split)
    flows = _average_periods(flows, split)
    new = dataset.Dataset(name, split, flows, masks.active_corridors(flows, *split.train))
    new.save()
    if split_former_states:
        estimates.write_parquet(folder / "former_states.parquet")
    return new


def read_table(csv_path, mid_year=False):
    """Read a CSV with flows, with all codes it has.

    Args:
        csv_path: CSV with the columns origin, destination, year and inflow, an OECD file, or the
            file of Beyer et al.
        mid_year: For the file of Beyer et al., let a year run from its middle to the middle of the
            next one. The last year of the file is then left out. Other files are not changed.

    Returns:
        A table with `origin`, `destination`, `year` and `flow`. A blank inflow stays empty.

    Raises:
        ValueError: If columns are missing, people are not counted one by one, or a corridor has two
            different flows in one year.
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
    if is_beyer and mid_year:
        # Their estimates run between migrant stocks dated mid-year and were then cut into calendar years,
        # so periods only get the estimates back if their years run from mid-year to mid-year too.
        following = table.with_columns(pl.col("year") - 1)
        table = table.join(following, on=CORRIDOR_YEAR, suffix="_following")
        table = table.select(*CORRIDOR_YEAR, flow=(pl.col("flow") + pl.col("flow_following")) / 2)
    return table


def _find_periods(table, split):
    """Return the split with periods, if the years of the CSV show that each of its rows covers one.

    Args:
        table: The table of `read_table`.
        split: The `YearSplit` as given.

    Returns:
        The split with the years of the CSV as its period starts, if it had none and the years within
        it are all more than one year apart. Otherwise the split as it is.

    Raises:
        ValueError: If these years do not fit the training, validation and evaluation years.
    """
    years = sorted(set(table["year"].filter(table["year"].is_between(split.train[0], split.evaluation[1]))))
    apart = all(later - earlier > 1 for earlier, later in itertools.pairwise(years))
    # Training, validation and evaluation need a period each.
    if split.period_starts or len(years) < 3 or not apart:
        return split
    ends = [year - 1 for year in years[1:]] + [split.evaluation[1]]
    periods = ", ".join(f"{first}-{last}" for first, last in zip(years, ends))
    logger.info("Read the years as the first years of periods: %s", periods)
    return dataclasses.replace(split, period_starts=tuple(years))


def _per_year(table, split):
    """Turn inflows that count a whole period into migrants per year.

    Args:
        table: The table of `read_table`.
        split: The `YearSplit`, with its periods.

    Returns:
        The table as it is if the split has no periods. Otherwise its rows within the split, with
        `flow` in migrants per year.

    Raises:
        ValueError: If the split has periods and the CSV has neither all of its years nor exactly the
            first years of the periods.
    """
    if not split.period_starts:
        return table
    table = table.filter(pl.col("year").is_between(split.train[0], split.evaluation[1]))
    needed = set(range(split.train[0], split.evaluation[1] + 1))
    present = set(table["year"])
    if present == needed:
        return table
    if present != set(split.period_starts):
        raise ValueError(f"The CSV has no flows for these years of the split: {sorted(needed - present)}.")
    ends = [*split.period_starts[1:], split.evaluation[1] + 1]
    lengths = [end - start for start, end in zip(split.period_starts, ends)]
    return table.with_columns(pl.col("flow") / pl.col("year").replace_strict(split.period_starts, lengths))


def _average_periods(flows, split):
    """Return one flow per corridor and period: the mean over its years that have a number.

    Args:
        flows: Table with `origin`, `destination`, `year` and `flow` in migrants per year.
        split: The `YearSplit`.

    Returns:
        The flows as they are if the split has no periods. Otherwise a sorted table with the same
        columns, where `year` is the first year of a period. A flow without any number stays empty.
    """
    if not split.period_starts:
        return flows
    starts = pl.Series(split.period_starts, dtype=pl.Int32)
    flows = flows.with_columns(year=starts.gather(starts.search_sorted(flows["year"], side="right") - 1))
    return flows.group_by(CORRIDOR_YEAR).agg(pl.col("flow").mean()).sort(CORRIDOR_YEAR)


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
    absent = sorted(set(split.years) - set(flows["year"]))
    if absent:
        raise ValueError(f"The CSV has no flows for these years of the split: {absent}.")
    first, last = store.covered_years()
    if split.train[0] < first or split.years[-1] > last + 1:
        raise ValueError(f"The split must lie between {first} and {last + 1}, the years with covariates.")


def countries_without_covariates(countries):
    """Return the countries for which the covariate tables have no population."""
    known = set(store.country_features(["population"])["country"])
    return [country for country in countries if country not in known]
