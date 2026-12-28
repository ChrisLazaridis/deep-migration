"""The classes every model extends. They do not depend on any modelling library."""

import abc

import joblib
import numpy as np

# A flow surges when log(1 + flow) rises by more than this from one year to the next, and it
# declines when it falls by more than this.
SURGE_THRESHOLD = 0.35
# A classifier forecasts a surge from this probability on.
SURGE_PROBABILITY = 0.5


def log_flow(flow):
    """Return log(1 + flow).

    Models that work in logs may forecast values between -1 and 0. Those stay finite here.

    Args:
        flow: Migrants, reported or forecast [rows].
    """
    return np.log1p(np.maximum(flow, -1 + 1e-12))


def log_change(flow, previous_flow):
    """Return the change in log(1 + flow) from the year before [rows]."""
    return log_flow(flow) - log_flow(previous_flow)


def is_surge(flow, previous_flow):
    """Return whether each flow surged from the year before [rows]."""
    return log_change(flow, previous_flow) > SURGE_THRESHOLD


def is_decline(flow, previous_flow):
    """Return whether each flow declined from the year before [rows]."""
    return log_change(flow, previous_flow) < -SURGE_THRESHOLD


class MigrationModel(abc.ABC):
    """Forecasts how many people move from each origin to each destination in a year.

    A model receives Polars tables with one row per corridor and year. The columns are
    `origin`, `destination`, `year`, `previous_flow_1` (the year before) up to
    `previous_flow_<history_years>`, the `pair_features`, and every country feature twice, as
    `origin_<feature>` and `destination_<feature>`. All covariates are from the year before.

    If `scaled_inputs` is true, the covariates arrive scaled: mean 0 and standard deviation 1 over all
    active corridors in the years the model trains on. The past flows then arrive twice: in migrants,
    and scaled as `scaled_previous_flow_1` and so on. If it is false, the covariates arrive in their
    own units and the past flows only in migrants.

    Subclasses list their inputs with the class attributes below and implement `fit` and
    `predict`. Their constructor arguments are the settings that tuning may choose.

    Attributes:
        name: Set by `registry.register_model`.
        history_years: How many past flows each row carries.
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


class SurgeClassifier(MigrationModel):
    """Forecasts the probability that a flow surges.

    The only difference to `MigrationModel` is that `predict` returns a probability between 0 and 1.
    A surge is forecast when it is at least `SURGE_PROBABILITY`.
    """


class Tunable:
    """Adds a choice of settings to a model, so that the tuner accepts it.

    Combine it with a model class: `class RandomForest(Tunable, MigrationModel)`. Models without
    it are never tuned.

    Attributes:
        grid: A few settings that are all tried, as dicts of constructor arguments. The first of
            the best ones wins. Leave it empty to search with `suggest` instead. A
            `SurgeClassifier` always needs a grid.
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
