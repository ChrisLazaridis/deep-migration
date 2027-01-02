"""A dataset: reported flows, a split by years, and a corridor mask."""

import dataclasses
import itertools
import json

import polars as pl

from deep_migration import registry
from deep_migration.data import features, masks, scaling

CORRIDOR = ["origin", "destination"]


@dataclasses.dataclass(frozen=True)
class YearSplit:
    """The years used for training, validation and evaluation, as (first, last) pairs.

    A flow covers one year, or a period of several years that is named by its first year.

    Attributes:
        train: First and last training year.
        validation: First and last validation year. It follows the training years without a gap.
        evaluation: First and last evaluation year. It follows the validation years without a gap.
        period_starts: The first year of every period, increasing, from the first training year on.
            The first validation and evaluation years are among them, and the last period ends with
            the last evaluation year. Empty if every year is its own period.
    """

    train: tuple[int, int]
    validation: tuple[int, int]
    evaluation: tuple[int, int]
    period_starts: tuple[int, ...] = ()

    def __post_init__(self):
        """Check that the three parts follow each other without gaps and that the periods fit them.

        Raises:
            ValueError: If the years do not follow each other, or the period starts do not fit them.
        """
        parts = (self.train, self.validation, self.evaluation)
        ordered = all(first <= last for first, last in parts)
        adjacent = self.train[1] + 1 == self.validation[0] and self.validation[1] + 1 == self.evaluation[0]
        if not (ordered and adjacent):
            raise ValueError(f"The training, validation and evaluation years must follow each other: {parts}.")
        starts = self.period_starts
        if not starts:
            return
        increasing = all(earlier < later for earlier, later in itertools.pairwise(starts))
        inside = starts[0] == self.train[0] and starts[-1] <= self.evaluation[1]
        if not (increasing and inside and {self.validation[0], self.evaluation[0]} <= set(starts)):
            raise ValueError(
                f"The periods must start in increasing years, the first in {self.train[0]}, none after "
                f"{self.evaluation[1]}, and one each in {self.validation[0]} and {self.evaluation[0]}: {starts}."
            )

    @property
    def years(self):
        """Return the first year of every period, from the first training year on, as a tuple."""
        return self.period_starts or tuple(range(self.train[0], self.evaluation[1] + 1))

    @property
    def validation_years(self):
        """Return the first years of the validation periods as a tuple."""
        return tuple(year for year in self.years if self.validation[0] <= year <= self.validation[1])

    @property
    def evaluation_years(self):
        """Return the first years of the evaluation periods as a tuple."""
        return tuple(year for year in self.years if self.evaluation[0] <= year <= self.evaluation[1])


class Dataset:
    """Gives models their training rows and forecast rows.

    Attributes:
        name: Name of the dataset and of its folder.
        split: The `YearSplit`.
        flows: Table with `origin`, `destination`, `year` and `flow`. `year` is the first year of a
            period, and `flow` the migrants per year, averaged over that period. An empty flow was
            listed in the source without a number.
        mask: Table with the `origin` and `destination` of the active corridors.
        countries: All countries that occur as an origin or a destination.
        periods: The first year of every period with flows, without gaps. Yearly flows from before the
            split are included, because they are the past flows of the first training years.
    """

    def __init__(self, name, split, flows, mask):
        """Keep the parts of the dataset and prepare the table of all corridors and years."""
        self.name = name
        self.split = split
        self.flows = flows
        self.mask = mask
        self.countries = pl.concat([flows["origin"], flows["destination"]]).unique().sort().to_list()
        self.periods = self._find_periods()
        self._panel = self._build_panel()

    @classmethod
    def load(cls, name):
        """Read a dataset that `save` wrote."""
        folder = registry.dataset_folder(name)
        if not folder.exists():
            raise FileNotFoundError(f"There is no dataset called '{name}'. Create it with build-dataset.")
        periods = json.loads((folder / "split.json").read_text())
        split = YearSplit(**{period: tuple(years) for period, years in periods.items()})
        flows = pl.read_parquet(folder / "flows.parquet")
        return cls(name, split, flows, pl.read_parquet(folder / "mask.parquet"))

    def save(self):
        """Write the dataset to its folder and return the folder."""
        folder = registry.dataset_folder(self.name)
        folder.mkdir(parents=True)
        self.flows.write_parquet(folder / "flows.parquet")
        self.mask.write_parquet(folder / "mask.parquet")
        (folder / "split.json").write_text(json.dumps(dataclasses.asdict(self.split), indent=2) + "\n")
        return folder

    def _find_periods(self):
        """Return the years of the split, and in yearly data also those before it, back to the first gap."""
        if self.split.period_starts:
            return self.split.years
        known = set(self.flows["year"])
        gaps = [year for year in range(min(known), self.split.train[0]) if year not in known]
        first = max(gaps) + 1 if gaps else min(known)
        return tuple(range(first, self.split.evaluation[1] + 1))

    def _build_panel(self):
        """Return one row per active corridor and period, sorted by corridor and year.

        `known_flow` is the flow as models see it in later years: the last reported one, or 0 if
        none was ever reported.
        """
        # Flows from before the split stay, so that a gap at its start is filled with an earlier flow.
        years = sorted({*self.split.years, *self.flows["year"].unique()})
        years = pl.DataFrame({"year": years}).cast(self.flows.schema["year"])
        panel = self.mask.join(years, how="cross").join(self.flows, on=[*CORRIDOR, "year"], how="left")
        panel = panel.sort(*CORRIDOR, "year")
        previous_reported = pl.col("flow").shift(1).is_not_null().over(CORRIDOR)
        return panel.with_columns(
            pl.col("flow").forward_fill().over(CORRIDOR).fill_null(0).alias("known_flow"),
            previous_reported.alias("previous_reported"),
        )

    def _with_history(self, history_years):
        """Return the panel with the past flows of every row."""
        lags = [
            pl.col("known_flow").shift(lag).over(CORRIDOR).alias(f"previous_flow_{lag}")
            for lag in range(1, history_years + 1)
        ]
        return self._panel.with_columns(lags)

    def training_rows(self, model, forecast_year):
        """Return what a model may learn from before it forecasts a year.

        Args:
            model: A model or model class. Its attributes say which columns and rows it needs.
            forecast_year: The year to forecast. Only earlier years are returned.

        Returns:
            The table described in `MigrationModel`, sorted by year, origin and destination.
        """
        rows = self._with_inputs(model, forecast_year).filter(pl.col("year") < forecast_year)
        if model.include_unreported:
            rows = rows.with_columns(pl.when(masks.is_reported_twice()).then("flow").alias("flow"))
        else:
            rows = rows.filter(masks.is_reported_twice())
        return rows.drop("known_flow", "previous_reported")

    def forecast_rows(self, model, year):
        """Return the rows of all active corridors in one year, without the flow to forecast."""
        rows = self._with_inputs(model, year).filter(pl.col("year") == year)
        return rows.drop("flow", "known_flow", "previous_reported")

    def _with_inputs(self, model, forecast_year):
        """Return the active corridors with their inputs, for the years a model trains on and the forecast year.

        The first of these years is a training year with `history_years` periods before it, and all
        covariates of the model reach back to the year before it.

        Args:
            model: A model or model class. Its attributes say which inputs it uses, and whether
                they are scaled.
            forecast_year: The year to forecast. No later year is returned.

        Returns:
            A table with the past flows and covariates of the model, sorted by year, origin and
            destination.

        Raises:
            ValueError: If the training period leaves the model no year to train on.
        """
        first = max(self.split.train[0], features.first_row_year(model.pair_features, model.country_features))
        years = [year for year in self.periods[model.history_years :] if year >= first]
        if not years or years[0] >= forecast_year:
            raise ValueError(
                f"The training period is too short: '{model.name}' has no year to train on. "
                "Its flows or covariates start too late."
            )
        rows = self._with_history(model.history_years)
        rows = rows.filter(pl.col("year").is_between(years[0], forecast_year)).sort("year", *CORRIDOR)
        rows = features.add_covariates(rows, model.pair_features, model.country_features, self.periods)
        if model.scaled_inputs:
            rows = scaling.scale_inputs(rows, model, forecast_year)
        return rows

    def scored_rows(self, year):
        """Return the rows on which forecasts of a year are scored.

        Returns:
            A table with `origin`, `destination`, `year`, `flow` and `previous_flow`, sorted by
            origin and destination.
        """
        rows = self._with_history(1).filter(pl.col("year") == year, masks.is_reported_twice())
        rows = rows.rename({"previous_flow_1": "previous_flow"})
        return rows.select(*CORRIDOR, "year", "flow", "previous_flow").sort(*CORRIDOR)
