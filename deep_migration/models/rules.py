"""Rules that forecast a flow from its own past. They fit no coefficients.

Some of them have one setting, such as the number of past years they use, which tuning chooses.
"""

import abc

import numpy as np
import polars as pl

from deep_migration import registry
from deep_migration.models import base


class Rule(base.MigrationModel):
    """A forecast that follows from the past flows alone, without training.

    The seed changes nothing.
    """

    uses_seed = False

    def fit(self, train, seed):
        """Learn nothing, because the rule follows from the past flows of the rows to forecast.

        Args:
            train: The training rows. Not used.
            seed: Not used.
        """


class LogHistoryRule(Rule):
    """A rule that combines the past `history_years` values of log(1 + flow).

    Subclasses set `history_years` and implement `combine`.
    """

    def predict(self, rows):
        """Forecast every corridor from its own past flows.

        Args:
            rows: Table with `previous_flow_1` up to `previous_flow_<history_years>`.

        Returns:
            Migrants [rows].
        """
        oldest_first = [f"previous_flow_{lag}" for lag in range(self.history_years, 0, -1)]
        history = rows.select(oldest_first).to_numpy()  # [rows, history_years]
        return np.expm1(self.combine(base.log_flow(history)))  # [rows]

    @abc.abstractmethod
    def combine(self, log_history):
        """Turn the past of every corridor into one forecast.

        Args:
            log_history: log(1 + flow) [rows, history_years], the oldest year first.

        Returns:
            The forecast of log(1 + flow) [rows].
        """


class WindowRule(base.Tunable, LogHistoryRule):
    """A rule over the last `window` years of log(1 + flow). Tuning chooses the window.

    Subclasses set `grid` and implement `combine_window`.

    Attributes:
        window: How many of the past years the rule uses, at most `history_years`.
    """

    history_years = 5

    def __init__(self, window=5):
        """Keep the window.

        Args:
            window: How many of the past years to use, from 1 to `history_years`.
        """
        self.window = window

    def combine(self, log_history):
        """Forecast from the newest `window` years.

        Args:
            log_history: log(1 + flow) [rows, history_years], the oldest year first.

        Returns:
            The forecast of log(1 + flow) [rows].
        """
        return self.combine_window(log_history[:, -self.window :])  # [rows]

    @abc.abstractmethod
    def combine_window(self, recent):
        """Turn the window of every corridor into one forecast.

        Args:
            recent: log(1 + flow) [rows, window], the oldest year first.

        Returns:
            The forecast of log(1 + flow) [rows].
        """


@registry.register_model("persistence")
class Persistence(LogHistoryRule):
    """Forecasts last year's flow."""

    def combine(self, log_history):
        """Return the newest value [rows] of log_history [rows, history_years]."""
        return log_history[:, -1]  # [rows]


@registry.register_model("rolling_mean")
class RollingMean(WindowRule):
    """Forecasts the mean of the last `window` log flows."""

    grid = ({"window": 5}, {"window": 4}, {"window": 3}, {"window": 2})

    def combine_window(self, recent):
        """Return the mean [rows] of recent [rows, window]."""
        return recent.mean(axis=1)  # [rows]


@registry.register_model("rolling_median")
class RollingMedian(WindowRule):
    """Forecasts the median of the last `window` log flows."""

    grid = ({"window": 5}, {"window": 4}, {"window": 3})

    def combine_window(self, recent):
        """Return the median [rows] of recent [rows, window]."""
        return np.median(recent, axis=1)  # [rows]


@registry.register_model("linear_drift")
class LinearDrift(WindowRule):
    """Extends the least-squares line through the last `window` log flows by one year."""

    grid = ({"window": 5}, {"window": 4}, {"window": 3})

    def combine_window(self, recent):
        """Return the line [rows] through recent [rows, window], one year ahead."""
        time = np.arange(1 - self.window, 1)  # [window], last year is 0
        slope, intercept = np.polyfit(time, recent.T, deg=1)  # [rows] each
        return intercept + slope  # [rows], at time 1


@registry.register_model("exponentially_weighted_mean")
class ExponentiallyWeightedMean(base.Tunable, LogHistoryRule):
    """Forecasts a weighted mean of the last 5 log flows, in which newer years weigh more.

    Attributes:
        ratio: The weight of a year divided by the weight of the year before it.
    """

    history_years = 5
    grid = ({"ratio": 2}, {"ratio": 3}, {"ratio": 4}, {"ratio": 6}, {"ratio": 8}, {"ratio": 16})

    def __init__(self, ratio=2.0):
        """Keep the ratio of the weights.

        Args:
            ratio: Positive weight of a year relative to the year before it.
        """
        self.ratio = ratio

    def combine(self, log_history):
        """Return the weighted mean [rows] of log_history [rows, history_years]."""
        weights = self.ratio ** np.arange(self.history_years)  # [history_years], oldest first
        return np.average(log_history, axis=1, weights=weights)  # [rows]


@registry.register_model("destination_scaled_persistence")
class DestinationScaledPersistence(Rule):
    """Scales last year's flow by how the total inflow of its destination changed."""

    history_years = 2

    def predict(self, rows):
        """Forecast last year's flow times the growth of its destination.

        The growth is the sum of last year's flows into the destination divided by the sum of the
        flows of the year before, both over the given rows of one year. It is 1 if the older sum
        is 0.

        Args:
            rows: Table with `destination`, `year`, `previous_flow_1` and `previous_flow_2`.

        Returns:
            Migrants [rows].
        """
        newer_total = pl.col("previous_flow_1").sum().over("destination", "year")
        older_total = pl.col("previous_flow_2").sum().over("destination", "year")
        growth = pl.when(older_total > 0).then(newer_total / older_total).otherwise(1)
        forecast = rows.select(pl.col("previous_flow_1") * growth)  # [rows, 1]
        return forecast.to_series().to_numpy()  # [rows]
