"""A dataset: reported flows, a split by years, and a corridor mask."""

import dataclasses
import json

import polars as pl

from deep_migration import registry
from deep_migration.data import features
from deep_migration.data import masks

CORRIDOR = ["origin", "destination"]


@dataclasses.dataclass(frozen=True)
class YearSplit:
    """The years used for training, validation and evaluation, as (first, last) pairs."""

    train: tuple[int, int]
    validation: tuple[int, int]
    evaluation: tuple[int, int]

    def __post_init__(self):
        """Check that the three periods follow each other without gaps."""
        periods = (self.train, self.validation, self.evaluation)
        ordered = all(first <= last for first, last in periods)
        adjacent = self.train[1] + 1 == self.validation[0] and self.validation[1] + 1 == self.evaluation[0]
        if not (ordered and adjacent):
            raise ValueError(f"The training, validation and evaluation years must follow each other: {periods}.")

    @property
    def validation_years(self):
        """Return the validation years as a range."""
        return range(self.validation[0], self.validation[1] + 1)

    @property
    def evaluation_years(self):
        """Return the evaluation years as a range."""
        return range(self.evaluation[0], self.evaluation[1] + 1)


class Dataset:
    """Gives models their training rows and forecast rows.

    Attributes:
        name: Name of the dataset and of its folder.
        split: The `YearSplit`.
        flows: Table with `origin`, `destination`, `year` and `flow`. An empty flow was listed in the
            source without a number.
        mask: Table with `origin`, `destination` and `first_active_year`, for active corridors only.
        countries: All countries that occur as an origin or a destination.
    """

    def __init__(self, name, split, flows, mask):
        """Keep the parts of the dataset and prepare the table of all corridors and years."""
        self.name = name
        self.split = split
        self.flows = flows
        self.mask = mask
        self.countries = pl.concat([flows["origin"], flows["destination"]]).unique().sort().to_list()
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

    def _build_panel(self):
        """Return one row per active corridor and year, sorted by corridor and year.

        `known_flow` is the flow as models see it in later years: the last reported one, or 0 if
        none was ever reported.
        """
        years = self.flows.select(pl.col("year").unique().sort())
        panel = self.mask.join(years, how="cross").join(self.flows, on=[*CORRIDOR, "year"], how="left")
        panel = panel.sort(*CORRIDOR, "year")
        previous_reported = pl.col("flow").shift(1).is_not_null().over(CORRIDOR)
        return panel.with_columns(
            pl.col("flow").forward_fill().over(CORRIDOR).fill_null(0).alias("known_flow"),
            previous_reported.alias("previous_reported"),
        )

    def _rows_with_history(self, history_years, forecast_year):
        """Return the panel of the corridors active before a year, with their past flows."""
        lags = [
            pl.col("known_flow").shift(lag).over(CORRIDOR).alias(f"previous_flow_{lag}")
            for lag in range(1, history_years + 1)
        ]
        return self._panel.with_columns(lags).filter(masks.is_active(forecast_year))

    def training_rows(self, model, forecast_year):
        """Return what a model may learn from before it forecasts a year.

        Args:
            model: A model or model class. Its attributes say which columns and rows it needs.
            forecast_year: The year to forecast. Only earlier years are returned.

        Returns:
            The table described in `MigrationModel`, sorted by year, origin and destination.
        """
        first_year = self.split.train[0] + model.history_years
        rows = self._rows_with_history(model.history_years, forecast_year)
        rows = rows.filter(pl.col("year").is_between(first_year, forecast_year - 1))
        if model.include_unreported:
            rows = rows.with_columns(pl.when(masks.is_reported_twice()).then("flow").alias("flow"))
        else:
            rows = rows.filter(masks.is_reported_twice())
        return self._finish(rows, model, ["flow"])

    def forecast_rows(self, model, year):
        """Return the rows of all active corridors in one year, without the flow to forecast."""
        rows = self._rows_with_history(model.history_years, year).filter(pl.col("year") == year)
        return self._finish(rows, model, [])

    def _finish(self, rows, model, extra_columns):
        """Sort the rows, keep the columns a model may see, and add its covariates."""
        history = [f"previous_flow_{lag}" for lag in range(1, model.history_years + 1)]
        rows = rows.sort("year", *CORRIDOR).select(*CORRIDOR, "year", *extra_columns, *history)
        return features.add_covariates(rows, model.pair_features, model.country_features, self.countries)

    def scored_rows(self, year):
        """Return the rows on which forecasts of a year are scored.

        Returns:
            A table with `origin`, `destination`, `year`, `flow` and `previous_flow`, sorted by
            origin and destination.
        """
        rows = self._rows_with_history(1, year).filter(pl.col("year") == year, masks.is_reported_twice())
        if year in self.split.evaluation_years:
            active_before = masks.is_active(self.split.evaluation[0])
            rows = rows.filter(active_before, ~pl.col("destination").is_in(masks.NOT_SCORED))
        rows = rows.rename({"previous_flow_1": "previous_flow"})
        return rows.select(*CORRIDOR, "year", "flow", "previous_flow").sort(*CORRIDOR)
