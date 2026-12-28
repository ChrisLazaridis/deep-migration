"""Fixed rules that forecast a flow from its own past. They learn nothing."""

import abc

import numpy as np
import polars as pl

from deep_migration import registry
from deep_migration.models import base


class FixedRule(base.MigrationModel):
    """A forecast that follows from the past flows alone, without training.

    The seed changes nothing.
    """

    uses_seed = False

    def fit(self, train, seed):
        """Learn nothing, because the rule is fixed.

        Args:
            train: The training rows. Not used.
            seed: Not used.
        """


class LogHistoryRule(FixedRule):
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


@registry.register_model("persistence")
class Persistence(LogHistoryRule):
    """Forecasts last year's flow."""

    def combine(self, log_history):
        """Return the newest value [rows] of log_history [rows, history_years]."""
        return log_history[:, -1]  # [rows]


class RollingMean(LogHistoryRule):
    """Forecasts the mean of the past log flows."""

    def combine(self, log_history):
        """Return the mean [rows] of log_history [rows, history_years]."""
        return log_history.mean(axis=1)  # [rows]


@registry.register_model("rolling_mean_3")
class RollingMean3(RollingMean):
    """Forecasts the mean of the last 3 log flows."""

    history_years = 3


@registry.register_model("rolling_mean_5")
class RollingMean5(RollingMean):
    """Forecasts the mean of the last 5 log flows."""

    history_years = 5


@registry.register_model("rolling_median_5")
class RollingMedian5(LogHistoryRule):
    """Forecasts the median of the last 5 log flows."""

    history_years = 5

    def combine(self, log_history):
        """Return the median [rows] of log_history [rows, history_years]."""
        return np.median(log_history, axis=1)  # [rows]


@registry.register_model("linear_drift_5")
class LinearDrift5(LogHistoryRule):
    """Extends the least-squares line through the last 5 log flows by one year."""

    history_years = 5

    def combine(self, log_history):
        """Return the line [rows] through log_history [rows, history_years], one year ahead."""
        time = np.arange(1 - self.history_years, 1)  # [history_years], last year is 0
        slope, intercept = np.polyfit(time, log_history.T, deg=1)  # [rows] each
        return intercept + slope  # [rows], at time 1


@registry.register_model("exponentially_weighted_mean_5")
class ExponentiallyWeightedMean5(LogHistoryRule):
    """Forecasts a mean of the last 5 log flows in which each year weighs twice the one before."""

    history_years = 5

    def combine(self, log_history):
        """Return the weighted mean [rows] of log_history [rows, history_years]."""
        weights = 2 ** np.arange(self.history_years)  # [history_years], oldest first
        return np.average(log_history, axis=1, weights=weights)  # [rows]


@registry.register_model("destination_scaled_persistence")
class DestinationScaledPersistence(FixedRule):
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
