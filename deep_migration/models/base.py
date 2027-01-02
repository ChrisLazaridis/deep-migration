"""The classes every model extends. They do not depend on any modelling library."""

import abc

import joblib
import numpy as np

# A flow surges when log(1 + flow) rises by more than this from one year to the next, and it
# declines when it falls by more than this.
SURGE_THRESHOLD = 0.35


def log_flow(flow):
    """Return log(1 + flow).

    Some models forecast slightly less than 0 migrants. That counts as 0, for every model alike.

    Args:
        flow: Migrants, reported or forecast [rows].
    """
    return np.log1p(np.maximum(flow, 0))


def log_change(flow, previous_flow):
    """Return the change in log(1 + flow) from the year before [rows]."""
    return log_flow(flow) - log_flow(previous_flow)


def is_surge(flow, previous_flow):
    """Return whether each flow surged from the year before [rows]."""
    return log_change(flow, previous_flow) > SURGE_THRESHOLD


def is_decline(flow, previous_flow):
    """Return whether each flow declined from the year before [rows]."""
    return log_change(flow, previous_flow) < -SURGE_THRESHOLD


def known_columns(rows):
    """Return the names of the columns `<covariate>_known` of a table, in their order."""
    return [column for column in rows.columns if column.endswith("_known")]


class MigrationModel(abc.ABC):
    """Forecasts how many people move from each origin to each destination per year.

    A model receives Polars tables with one row per corridor and period. A period is one year, or
    several years in a dataset of periods, and `year` is its first one. Flows are migrants per year.
    The columns are `origin`, `destination`, `year`, `previous_flow_1` (the period before) up to
    `previous_flow_<history_years>`, the `pair_features`, and every country feature twice, as
    `origin_<feature>` and `destination_<feature>`. All covariates describe the period before.

    If `scaled_inputs` is true, the covariates arrive scaled: mean 0 and standard deviation 1 over all
    active corridors in the years the model trains on. The past flows then arrive twice: in migrants,
    and scaled as `scaled_previous_flow_1` and so on. If it is false, the covariates arrive in their
    own units and the past flows only in migrants.

    A covariate that starts later than the first training year is 0 until then, or empty if the inputs
    are not scaled. An extra column `<covariate>_known` is 0 in these rows and 1 in all others. See
    `known_columns`. Datasets whose training years start later have no such column.

    Subclasses list their inputs with the class attributes below and implement `fit` and
    `predict`. Their constructor arguments are the settings that tuning may choose.

    Attributes:
        name: Set by `registry.register_model`.
        history_years: How many past flows each row carries, one per period.
        pair_features: Names of the covariates that describe a corridor.
        country_features: Names of the covariates that describe a country.
        scaled_inputs: False if the model wants its inputs unscaled, as described above.
        include_unreported: Training rows are those whose flow was reported in that year and in the
            year before. If this is true, the other rows are included too, with an empty `flow`.
            Graph models need them to build complete graphs.
        uses_seed: False if the seed changes nothing, so that the model is trained only once.
        device: Where to compute, such as "cpu" or "cuda:0". Set before `fit` is called.
    """

    name = None
    history_years = 1
    pair_features = ()
    country_features = ()
    scaled_inputs = True
    include_unreported = False
    uses_seed = True
    device = "cpu"

    @abc.abstractmethod
    def fit(self, train, seed):
        """Learn from past years.

        Args:
            train: The table described above, plus the column `flow` with the migrants of that year.
            seed: Seed for anything random.
        """

    @abc.abstractmethod
    def predict(self, rows):
        """Forecast one value per row.

        Args:
            rows: The table described above, without `flow`.

        Returns:
            A NumPy array [rows] with the expected number of migrants, in the order of the rows.
        """

    def save(self, path):
        """Write the fitted model to a file."""
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path):
        """Read a model written by `save`."""
        return joblib.load(path)


class Tunable:
    """Adds a choice of settings to a model, so that the tuner accepts it.

    Combine it with a model class: `class RandomForest(Tunable, MigrationModel)`. Models without
    it are never tuned.

    Attributes:
        grid: A few settings that are all tried, as dicts of constructor arguments. The first of
            the best ones wins. Leave it empty to search with `suggest` instead.
        trials: How many settings the search tries.
    """

    grid = ()
    trials = 100

    @staticmethod
    def suggest(trial):
        """Choose the settings of one trial.

        Args:
            trial: An Optuna trial.

        Returns:
            A dict of constructor arguments.

        Raises:
            NotImplementedError: If a model with an empty grid does not define its own `suggest`.
        """
        raise NotImplementedError("A tunable model needs either a grid or its own `suggest`.")

    @staticmethod
    def complexity(settings):
        """Return a sortable value that is lower for simpler settings.

        If it is None, the search takes the settings with the lowest error. Otherwise it takes the
        simplest ones among those that are about as good as the best.
        """
        return None

    def fit_with_checkpoints(self, train, rows, seed):
        """Fit the model and forecast at every point where training could stop.

        Args:
            train: The training rows.
            rows: The rows to forecast.
            seed: Seed for anything random.

        Returns:
            A dict from the number of epochs to the forecasts [rows] at that point. Models that do
            not train in epochs return a single entry with the key None. For the others, the tuner
            passes the chosen number to the constructor as `epochs`.
        """
        self.fit(train, seed)
        return {None: self.predict(rows)}
